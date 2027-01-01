"""Reference motion, residual action and the terms of the mjlab environment.

One control step in ``ManagerBasedRlEnv.step`` runs in this order::

    process_action     target = reference[k + 1] + filtered action
    10 physics steps   mj_step leaves body poses and contacts one substep behind qpos
    terminations, rewards, metrics      compare with reference[k + 1]   -> PenSpinCommandTerm.outcome
    "step" event       disturbance pulses (optional)                    -> PenSpinCommandTerm.advance_disturbances
    forward(), command update (k += 1)
    observations       reference[k], next, future5, future10            -> PenSpinCommandTerm.observed

``PenSpinCommandTerm`` computes all terms of a phase at once, and the managers read them by name through
:class:`Term`. mjlab multiplies each reward by its weight and by the step duration.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_mul
from torch import Tensor

from ...core import allex_hand as hand
from ...core import task_spec as task
from ...core.dr_spec import NOMINAL_DR, PenSpinDRSpec
from ...core.pen import PEN_BODY_NAME, PEN_JOINT_NAME
from ...core.start_states import ACTION_ARRAYS
from ..gym_env.resources import ClipSelection, load_library, load_start_states
from .reactive_randomization import MODEL_FIELDS, ModelRandomizer
from .reactive_torch_task import TorchDisturbances, TorchDRParams
from .scene import HAND, PEN, PEN_CONTACTS, SELF_CONTACTS
from .torch_task import TorchEvaluationStarts, TorchMotionLibrary, TorchStartSampler, TorchStartStates, TorchTask, pen_axis_error

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

COMMAND, ACTION = "motion", "fingers"  # Names of the terms in the managers.
NEVER = (1e9, 1e9)


@contextmanager
def _preserved(tensors: Sequence[Tensor]) -> Iterator[None]:
    saved = [(tensor, tensor.clone()) for tensor in tensors]
    try:
        yield
    finally:
        for tensor, value in saved:
            tensor.copy_(value)


class Outcome(NamedTuple):
    """The state after the physics steps, compared with its reference frame."""

    state: task.PenSpinState
    rewards: dict[str, Tensor]
    conditions: dict[str, Tensor]
    metrics: dict[str, Tensor]


@dataclass(frozen=True)
class Term:
    """Manager term that reads one named value, for example ``Term("rewards", "pen_pos")``."""

    source: str
    name: str

    def __call__(self, env: ManagerBasedRlEnv) -> Tensor:
        command = env.command_manager.get_term(COMMAND)
        if self.source == "observed":
            return command.observed()[self.name]
        if self.source == "actor_observed":
            return command.actor_observed()[self.name]
        return getattr(command.outcome(), self.source)[self.name]

    def evaluation_context(self) -> AbstractContextManager[None]:
        """JAXBL asks every custom term how to preserve its state. This one has none."""
        return nullcontext()


@dataclass(frozen=True)
class RandomizeModel:
    """Reset event that gives every new episode its own pen and hand."""

    model_fields: ClassVar[tuple[str, ...]] = MODEL_FIELDS  # mjlab allocates them per environment.

    def __call__(self, env: ManagerBasedRlEnv, env_ids: Tensor) -> None:
        env.command_manager.get_term(COMMAND).randomize(env_ids)

    def evaluation_context(self) -> AbstractContextManager[None]:
        return nullcontext()


@dataclass(frozen=True)
class AdvanceDisturbances:
    """Step event for mid-episode disturbance pulses applied to the pen."""

    def __call__(self, env: ManagerBasedRlEnv, env_ids: None) -> None:
        env.command_manager.get_term(COMMAND).advance_disturbances()

    def evaluation_context(self) -> AbstractContextManager[None]:
        return nullcontext()


# --- Reference motion -----------------------------------------------------------------------------
@dataclass(kw_only=True)
class PenSpinCommandTermCfg(CommandTermCfg):
    """``fixed_start_frame`` turns off random starts and lets the clips take turns, one per episode.

    ``start_states`` is a recording of ``core.start_states`` for the episodes that start inside a clip.
    An episode tracks one clip and truncates at its last frame, matching ``AllexPenSpinGymEnv``.
    """

    resampling_time_range: tuple[float, float] = NEVER  # The term watches the end of the clips itself.
    task_spec: task.PenSpinTaskSpec = task.DEFAULT_TASK
    coupling_mode: hand.CouplingMode = "quartic"
    clip_names: ClipSelection = None
    clip_dir: Path | str | None = None
    fixed_clip: str | int | None = None
    fixed_start_frame: int | None = None
    start_states: Path | str | None = None
    obs_noise: bool = True
    show_ghost_target: bool = False  # Draw the reference pen into rendered images. Physics never sees it.
    dr_spec: PenSpinDRSpec = NOMINAL_DR

    def build(self, env: ManagerBasedRlEnv) -> PenSpinCommandTerm:
        return PenSpinCommandTerm(self, env)


class PenSpinCommandTerm(CommandTerm):
    """Clip and frame of every environment, reference state initialization and all task terms."""

    cfg: PenSpinCommandTermCfg

    def __init__(self, cfg: PenSpinCommandTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        spec, device = cfg.task_spec, self.device
        library = load_library(
            cfg.clip_names, cfg.coupling_mode, fixed_clip=cfg.fixed_clip, fixed_start_frame=cfg.fixed_start_frame, clip_dir=cfg.clip_dir
        )
        if abs(library.dt - env.step_dt) > 1e-9:
            raise ValueError(f"The clips have a frame interval of {library.dt} s, but control runs at {env.step_dt} s")
        self.library = TorchMotionLibrary(library, device)
        self.starts = TorchStartStates(load_start_states(library, cfg.start_states), device)
        self.sampler = TorchStartSampler(library.lengths, library.dt, spec.sampling, device)
        self.task = TorchTask(spec, device)
        self.obs_noise = cfg.obs_noise
        self.dr_spec = cfg.dr_spec
        self.dr = TorchDRParams(self.num_envs, cfg.dr_spec, device)
        self.pulses = TorchDisturbances(self.num_envs, cfg.dr_spec.disturbance, device)
        self.randomizer = ModelRandomizer(env.sim) if cfg.dr_spec.enabled else None
        self.max_clip_returns = (self.library.lengths - 1) * self.task.max_step_reward  # From the first to the last frame.

        def integers(values) -> Tensor:
            return torch.tensor([int(value) for value in values], dtype=torch.long, device=device)

        model = env.sim.mj_model
        joints = [model.joint(f"{HAND}/{name}") for name in hand.JOINT_NAMES]
        pen_joint = model.joint(f"{PEN}/{PEN_JOINT_NAME}")
        active, passive = list(hand.ACTIVE_IN_FULL), list(hand.PASSIVE_IN_FULL)
        qpos, dofs = integers(j.qposadr[0] for j in joints), integers(j.dofadr[0] for j in joints)
        self._active_qpos, self._passive_qpos, self._active_dofs = qpos[active], qpos[passive], dofs[active]
        self._reset_qpos = torch.cat((qpos[active], qpos[passive], pen_joint.qposadr[0] + torch.arange(7, device=device)))
        self._reset_dofs = torch.cat((dofs[active], dofs[passive], pen_joint.dofadr[0] + torch.arange(6, device=device)))
        self._pen_body = model.body(f"{PEN}/{PEN_BODY_NAME}").id
        self._pen_qpos, self._pen_dof = int(pen_joint.qposadr[0]), int(pen_joint.dofadr[0])
        self._fingertips = integers(model.site(f"{HAND}/{name}").id for name in hand.FINGERTIP_NAMES)
        self._actuators = integers(model.actuator(f"{HAND}/{name}").id for name in hand.ACTUATOR_NAMES)
        self._target_ids = integers(env.scene[HAND].find_joints(hand.ACTIVE_JOINT_NAMES, preserve_order=True)[0])
        links = [name.split("/")[-1] for name in env.scene[PEN_CONTACTS].primary_names]
        if set(links) != set(hand.HAND_CONTACT_LINK_NAMES) or len(links) != hand.NUM_HAND_CONTACT_LINKS:
            raise RuntimeError(f"Expected {hand.NUM_HAND_CONTACT_LINKS} hand contact links, got {links}")
        self._force_columns = integers(links.index(name) for name in hand.HAND_CONTACT_LINK_NAMES)
        self._distal_indices = integers(hand.DISTAL_CONTACT_INDICES)
        self._palm_position = torch.tensor(hand.PALM_POS_W, device=device)
        self._palm_quat = torch.tensor(hand.PALM_QUAT_W, device=device)
        self._palm_rotation = torch.tensor(hand.palm_rotation_w(), dtype=torch.float32, device=device)
        self._x_axis = torch.tensor((1.0, 0.0, 0.0), device=device)

        self._critic_clips = {term.name: term.clip for term in task.CRITIC_OBSERVATIONS if term.clip is not None}
        self._actor_clips = {term.name: term.clip for term in task.ACTOR_OBSERVATIONS if term.clip is not None}

        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.start_steps = torch.zeros_like(self.clip_ids)
        self.time_steps = torch.zeros_like(self.clip_ids)  # Clip frame of the current observation.
        self._episodes = torch.arange(self.num_envs, device=device)  # Selects the clip if starts are fixed.
        self._evaluation: TorchEvaluationStarts | None = None
        self._fresh = torch.zeros(self.num_envs, dtype=torch.bool, device=device)  # Reset since the last update.
        self._any_fresh = False
        self._force = torch.zeros((self.num_envs, hand.NUM_HAND_CONTACT_LINKS), device=device)  # Pen on all 16 hand links.
        self._pen_axis = torch.zeros((self.num_envs, 3), device=device)  # At the previous control step.
        self._updated_at = 0  # common_step_counter of the last clock update
        self._clear_cache()

    def _clear_cache(self) -> None:
        self._outcome: Outcome | None = None
        self._outcome_at = -1
        self._observed: dict[str, Tensor] | None = None
        self._actor_observed: dict[str, Tensor] | None = None

    def randomize(self, env_ids: Tensor) -> None:
        if self.randomizer is None:
            return
        self.dr.sample(env_ids)
        self.randomizer.write(env_ids, self.dr)
        self._observed = None
        self._actor_observed = None

    def advance_disturbances(self) -> None:
        if not (self.dr_spec.enabled and self.dr_spec.disturbance.enabled):
            return
        suppressed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        force, torque = self.pulses.step(suppressed).split(3, dim=1)
        rotation = self._palm_rotation.T
        self._env.sim.data.xfrc_applied[:, self._pen_body] = torch.cat((force @ rotation, torque @ rotation), dim=1)

    def drive(self, target: Tensor, env_ids: Tensor | None = None) -> Tensor:
        """The motor controller closes its loop on the biased encoder, so it settles at ``target - bias``."""
        if not self.dr_spec.enabled:
            return target
        bias = self.dr["encoder_bias_rad"] if env_ids is None else self.dr["encoder_bias_rad"][env_ids]
        return torch.clamp(target - bias, self.task.lower, self.task.upper)

    def _step_limit(self) -> int:
        """The configuration decides, because JAXBL can override the episode length of the task."""
        return round(self._env.max_episode_length_s / self._env.step_dt)

    @property
    def command(self) -> Tensor:
        ref = self.library.reference(self.clip_ids, self.time_steps)
        return torch.cat((ref.joint_pos, ref.pen_pos_palm, ref.pen_axis_palm), dim=1)

    def target_joint_pos(self) -> Tensor:
        """Reference that the next action corrects."""
        return self.library.lookup(self.clip_ids, self.time_steps + 1)["joint_pos"]

    @property
    def show_ghost_target(self) -> bool:
        return self.cfg.show_ghost_target

    @show_ghost_target.setter
    def show_ghost_target(self, value: bool) -> None:
        self.cfg.show_ghost_target = value

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        """``ManagerBasedRlEnv.render`` calls this between updating the scene and drawing it."""
        super().debug_vis(visualizer)
        scene = getattr(visualizer, "_mjv_scene", None)  # Only the MuJoCo renderers have one, Viser does not.
        if not self.show_ghost_target or scene is None:
            return
        from ...viz.ghost import add_ghost_pen_to_scene

        ref = self.library.reference(self.clip_ids, self.time_steps)
        row = visualizer.env_idx
        add_ghost_pen_to_scene(scene, ref.pen_pos_palm[row].cpu().numpy(), ref.pen_quat_palm[row].cpu().numpy())

    # Clock and resets. ``_reset_idx`` calls ``reset``, which resamples, before ``compute`` updates.
    def _update_metrics(self) -> None:
        pass  # ``Outcome.metrics`` goes to the metrics manager, which also handles automatic resets.

    def _update_command(self, env_ids: Tensor | None) -> None:
        if env_ids is None:
            started = self._fresh.nonzero().flatten() if self._any_fresh else None
            self.time_steps += (~self._fresh).long()
            if started is not None:
                self._force[started] = self._contact_force()[started]
                self._fresh[started] = False
            self._any_fresh = False
            self.sampler.tick()
            self._updated_at = self._env.common_step_counter
        else:  # The clocks of the other environments must not move.
            self._force[env_ids] = self._contact_force()[env_ids]
            self._fresh[env_ids] = False
        self._observed = None
        self._actor_observed = None

    def _resample_command(self, env_ids: Tensor) -> None:
        self._record_episodes(env_ids)
        if self.cfg.fixed_start_frame is not None:
            clip_ids = self._episodes[env_ids] % self.library.num_clips
            steps = torch.full_like(clip_ids, self.cfg.fixed_start_frame)
            self._episodes[env_ids] += 1
        elif self._evaluation is not None:
            clip_ids, steps = self._evaluation.sample(env_ids)
        else:
            clip_ids, steps = self.sampler.sample(len(env_ids))
        steps, start = self.starts.choose(clip_ids, steps)
        self.clip_ids[env_ids], self.start_steps[env_ids], self.time_steps[env_ids] = clip_ids, steps, steps
        self._fresh[env_ids] = True
        self._any_fresh = True
        self._observed = None
        self._actor_observed = None
        if self.dr_spec.enabled:
            self.pulses.reset(env_ids)
        self._write_start(env_ids, start)

    def start_evaluation(self) -> None:
        """Start the coming episodes from ``evaluation_start`` until ``evaluation_context`` ends."""
        self._evaluation = TorchEvaluationStarts(self.library.lengths, self.num_envs)

    def _record_episodes(self, env_ids: Tensor) -> None:
        """Report finished episodes to the sampler. Interrupted ones say nothing about difficulty."""
        manager = self._env.termination_manager
        # An automatic reset inside step() comes before the clock update, a separate reset() after it.
        behind = int(self._env.common_step_counter != self._updated_at)
        ends = self.time_steps[env_ids] + behind
        starts = self.start_steps[env_ids]
        valid = manager.dones[env_ids] & (ends > starts)
        self.sampler.record(self.clip_ids[env_ids], starts, ends, manager.terminated[env_ids], valid)

    def _write_start(self, env_ids: Tensor, start: dict[str, Tensor]) -> None:
        quat = quat_mul(self._palm_quat.expand(len(env_ids), 4), start["pen_quat_palm"])
        position = self._palm_position + start["pen_pos_palm"] @ self._palm_rotation.T
        # A free joint stores the angular velocity in the frame of the body.
        inverse = start["pen_quat_palm"] * torch.tensor((1.0, -1.0, -1.0, -1.0), device=self.device)
        spin = quat_apply(inverse, start["pen_ang_vel_palm"])
        velocity = start["pen_lin_vel_palm"] @ self._palm_rotation.T
        data, rows = self._env.sim.data, env_ids[:, None]
        data.qpos[rows, self._reset_qpos] = torch.cat((start["joint_pos"], start["passive_joint_pos"], position, quat), dim=1)
        data.qvel[rows, self._reset_dofs] = torch.cat((start["joint_vel"], start["passive_joint_vel"], velocity, spin), dim=1)
        if self.dr_spec.enabled:
            data.xfrc_applied[env_ids, self._pen_body] = 0.0
        # Keep the drives of the start state until the first action. The scene copies the targets to ctrl.
        self._env.action_manager.get_term(ACTION).start(env_ids, start)
        target = self.drive(start["joint_target"], env_ids)
        self._env.scene[HAND].set_joint_position_target(target, joint_ids=self._target_ids, env_ids=env_ids)
        self._pen_axis[env_ids] = quat_apply(start["pen_quat_palm"], self._x_axis.expand(len(env_ids), 3))

    def read_start(self) -> dict[str, Tensor]:
        """The present state of every environment, from which an episode could start (``core.start_states``)."""
        data, action = self._env.sim.data, self._env.action_manager.get_term(ACTION)
        widths = hand.NUM_ACTIVE, hand.NUM_PASSIVE
        joint_pos, passive_pos, position, quat = data.qpos[:, self._reset_qpos].split((*widths, 3, 4), dim=1)
        joint_vel, passive_vel, velocity, spin = data.qvel[:, self._reset_dofs].split((*widths, 3, 3), dim=1)
        inverse = self._palm_quat * torch.tensor((1.0, -1.0, -1.0, -1.0), device=self.device)
        quat = quat_mul(inverse.expand(self.num_envs, 4), torch.nn.functional.normalize(quat))
        return {
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "passive_joint_pos": passive_pos,
            "passive_joint_vel": passive_vel,
            "pen_pos_palm": (position - self._palm_position) @ self._palm_rotation,
            "pen_quat_palm": quat,
            "pen_lin_vel_palm": velocity @ self._palm_rotation,
            "pen_ang_vel_palm": quat_apply(quat, spin),
            **{name: getattr(action, name) for name in ACTION_ARRAYS},
        }

    # Task terms.
    def _contact_force(self) -> Tensor:
        return torch.linalg.vector_norm(self._env.scene[PEN_CONTACTS].data.force[:, self._force_columns], dim=2)

    def _read_state(self) -> task.PenSpinState:
        data, action = self._env.sim.data, self._env.action_manager.get_term(ACTION)
        qpos, qvel = data.qpos[:], data.qvel[:]
        joint_pos, joint_vel = qpos[:, self._active_qpos], qvel[:, self._active_dofs]
        pen, speed = qpos[:, self._pen_qpos :][:, :7], qvel[:, self._pen_dof :][:, :6]
        quat, rotation = torch.nn.functional.normalize(pen[:, 3:]), self._palm_rotation
        if self.dr_spec.enabled:
            torque = self.dr.kp * (data.ctrl[:, self._actuators] - joint_pos) - self.dr.kv * joint_vel
            actuator_torque = torch.clamp(torque, -self.task.effort_limit, self.task.effort_limit)
        else:
            actuator_torque = self.task.drive_torque(data.ctrl[:, self._actuators], joint_pos, joint_vel)
        return task.PenSpinState(
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            passive_joint_pos=qpos[:, self._passive_qpos],
            fingertip_pos_palm=(data.site_xpos[:, self._fingertips] - self._palm_position) @ rotation,
            pen_pos_palm=(pen[:, :3] - self._palm_position) @ rotation,
            pen_axis_palm=quat_apply(quat, self._x_axis.expand(self.num_envs, 3)) @ rotation,
            pen_lin_vel_palm=speed[:, :3] @ rotation,
            pen_ang_vel_palm=quat_apply(quat, speed[:, 3:]) @ rotation,
            actuator_torque=actuator_torque,
            action=action.action,
            prev_action=action.prev_action,
            prev_prev_action=action.prev_prev_action,
            self_collisions=(self._env.scene[SELF_CONTACTS].data.found > 0).sum(dim=1),
            joint_target=action.joint_target,
            fingertip_contact_force=self._force[:, self._distal_indices],
            disturbance_wrench_palm=self.pulses.wrench,
            hand_link_contact_force=self._force,
        )

    def outcome(self) -> Outcome:
        """Rewards, terminations and metrics of the current step, computed on first use."""
        env = self._env
        if self._outcome is None or self._outcome_at != env.common_step_counter:
            with wp.ScopedDevice(env.sim.wp_device):  # Refresh the fingertips at a tenth of the cost of forward().
                mjwarp.kinematics(env.sim.wp_model, env.sim.wp_data)
            self._force.copy_(self._contact_force())
            state, steps = self._read_state(), self.time_steps + 1
            ref = self.library.reference(self.clip_ids, steps)
            completed = self.library.completed(self.clip_ids, steps)
            terminated, _, conditions = self.task.terminations(state, ref, completed, env.episode_length_buf, self._step_limit())
            # A failure wins over a truncation. mjlab would report both.
            conditions |= {name: conditions[name] & ~terminated for name in ("clip_completed", "time_out")}
            travel = torch.atan2(
                torch.linalg.vector_norm(torch.linalg.cross(self._pen_axis, state.pen_axis_palm), dim=1),
                (self._pen_axis * state.pen_axis_palm).sum(dim=1),
            )
            self._pen_axis.copy_(state.pen_axis_palm)
            rewards = self.task.reward_terms(state, ref)
            reward, ceiling = self.task.step_reward(rewards), self.max_clip_returns[self.clip_ids]
            metrics = {
                "pen_pos_err_mm": 1e3 * torch.linalg.vector_norm(state.pen_pos_palm - ref.pen_pos_palm, dim=1),
                "pen_axis_err_deg": torch.rad2deg(pen_axis_error(state.pen_axis_palm, ref.pen_axis_palm)),
                "fingertip_err_mm": 1e3 * torch.linalg.vector_norm(state.fingertip_pos_palm - ref.fingertip_pos_palm, dim=2).mean(1),
                "joint_vel_max_ratio": (state.joint_vel.abs() / self.task.velocity_limit).amax(dim=1),
                "pen_spin_rad": travel,
                "clip_progress": (steps / (self.library.lengths[self.clip_ids] - 1)).clamp(0, 1),
                "episode_steps": torch.ones_like(travel),
                # The mean and the sum over the episode are the fractions of the Gymnasium backend.
                "reward_frac_of_max": reward / self.task.max_step_reward,
                "clip_return_frac_of_max": reward / ceiling,
                "max_possible_return": ceiling,
            }
            metrics = {name: _finite(value) for name, value in metrics.items()}
            self._outcome = Outcome(state, rewards, conditions, metrics)
            self._outcome_at = env.common_step_counter
        return self._outcome

    def _sanitize_terms(self, terms: dict[str, Tensor], clips: dict[str, tuple[float, float]]) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for name, value in terms.items():
            bounds = clips.get(name)
            if bounds is not None:
                lo, hi = bounds
                out[name] = torch.nan_to_num(value, nan=0.0, posinf=hi, neginf=lo).clamp(lo, hi)
            else:
                out[name] = _finite(value)
        return out

    def observed(self) -> dict[str, Tensor]:
        """All observation terms without noise and scale, clipped per ``core.task_spec``, computed once per update."""
        if self._observed is None:
            state = self._read_state()
            ref = self.library.reference(self.clip_ids, self.time_steps)
            radius = self.dr.radius if self.dr_spec.enabled else None
            half_length = self.dr.half_length if self.dr_spec.enabled else None
            dr_encoded = self.dr.encoded if self.dr_spec.enabled else None
            terms = self.task.observation_terms(
                state,
                ref,
                dr_encoded=dr_encoded,
                encoder_bias=None,
                pen_radius=radius,
                pen_half_length=half_length,
            )
            self._observed = self._sanitize_terms(terms, self._critic_clips)
            if self.dr_spec.enabled:
                bias = self.dr["encoder_bias_rad"]
                biased = {
                    **terms,
                    "joint_pos_rel": terms["joint_pos_rel"] + bias,
                    "joint_tracking_err": terms["joint_tracking_err"] - bias,
                    "active_joint_pos_err": terms["active_joint_pos_err"] + bias,
                }
                self._actor_observed = self._sanitize_terms(biased, self._actor_clips)
            else:
                self._actor_observed = self._observed
        return self._observed

    def actor_observed(self) -> dict[str, Tensor]:
        """Actor observation terms without noise and scale (includes encoder bias when DR is enabled)."""
        if self._actor_observed is None:
            self.observed()
        return self._actor_observed

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        counters = self._updated_at, self.sampler.steps, self._any_fresh, self._evaluation
        dr_model = (
            (*(getattr(self._env.sim.model, name)[:] for name in MODEL_FIELDS), self._env.sim.data.xfrc_applied[:])
            if self.randomizer is not None
            else ()
        )
        tensors = (
            self.time_left, self.command_counter, self.clip_ids, self.start_steps, self.time_steps,
            self._episodes, self._fresh, self._force, self._pen_axis,
            *self.sampler.state, *self.dr.state, *self.pulses.state, *dr_model,
        )  # fmt: skip
        with _preserved(tensors):
            try:
                yield
            finally:
                self._updated_at, self.sampler.steps, self._any_fresh, self._evaluation = counters
                self._clear_cache()


def _finite(value: Tensor) -> Tensor:
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


# --- Action ---------------------------------------------------------------------------------------
@dataclass(kw_only=True)
class PenSpinResidualActionTermCfg(ActionTermCfg):
    entity_name: str = HAND

    def build(self, env: ManagerBasedRlEnv) -> PenSpinResidualActionTerm:
        return PenSpinResidualActionTerm(self, env)


class PenSpinResidualActionTerm(ActionTerm):
    """Low-pass filtered correction of the reference joint positions, in ``ACTIVE_JOINT_NAMES`` order."""

    def __init__(self, cfg: PenSpinResidualActionTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._command: PenSpinCommandTerm = env.command_manager.get_term(COMMAND)
        self._joint_ids = torch.tensor(self._entity.find_joints(hand.ACTIVE_JOINT_NAMES, preserve_order=True)[0], device=self.device)
        shape = (self.num_envs, self.action_dim)
        (
            self.action,
            self.prev_action,
            self.prev_prev_action,
            self.filtered,
            self.joint_target,
            self.target,
        ) = torch.zeros((6, *shape), device=self.device)

    @property
    def action_dim(self) -> int:
        return hand.NUM_ACTIVE

    @property
    def raw_action(self) -> Tensor:
        return self.action

    def process_actions(self, actions: Tensor) -> None:
        self.prev_prev_action.copy_(self.prev_action)
        self.prev_action.copy_(self.action)
        self.action.copy_(actions.clamp(-1, 1))
        target, filtered = self._command.task.joint_target(self.action, self.filtered, self._command.target_joint_pos())
        self.joint_target.copy_(target)
        self.target.copy_(self._command.drive(target))
        self.filtered.copy_(filtered)

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self.target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Tensor | slice | None = None) -> None:
        """Nothing to do yet: mjlab resets the command after the actions, and only then is the start state known."""

    def start(self, env_ids: Tensor, start: dict[str, Tensor]) -> None:
        for name in ACTION_ARRAYS:
            getattr(self, name)[env_ids] = start[name]

    def evaluation_context(self) -> AbstractContextManager[None]:
        return _preserved((self.action, self.prev_action, self.prev_prev_action, self.filtered, self.joint_target, self.target))
