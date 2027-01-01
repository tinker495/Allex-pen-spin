"""Command, action and terms of the blind reactive 3D spin tasks in mjlab.

One control step in ``ManagerBasedRlEnv.step`` runs in the order of ``gym_env/reactive_env.py``::

    process_action      filtered joint target
    10 physics steps    mj_step leaves body poses and contacts one substep behind qpos
    terminations, rewards, metrics    under the command that the actor saw   -> SpinCommandTerm.outcome
    "step" event        vanish or reappear, disturbance pulse                -> SpinCommandTerm.advance_events
    forward()
    command update      new command, then one frame + current blind extras   -> SpinCommandTerm._record
    observations        read what was recorded

Reading an observation changes nothing. The history and the noise advance in ``_record`` only.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import mujoco_warp as mjwarp
import numpy as np
import torch
import warp as wp
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.lab_api.math import quat_apply
from torch import Tensor

from ...core import allex_hand as hand
from ...core import blind_spec as blind
from ...core.pen import PEN_BODY_NAME, PEN_JOINT_NAME
from ..gym_env.reactive_tasks import ReactiveOptions, StartGrasps, start_grasps
from .mdp import NEVER, _finite, _preserved
from .reactive_randomization import MODEL_FIELDS, ModelRandomizer
from .reactive_torch_task import (
    PenPlacement,
    TorchBlindState,
    TorchDisturbances,
    TorchDRParams,
    TorchReactiveTask,
    TorchSpinCommands,
    TorchVanishReappear,
    _bound,
    axis_rotation_vector,
    is_pen_cradled_torch,
    norm,
    quat_mul,
    uniform,
)
from .scene import HAND, PEN, PEN_CONTACTS, SELF_CONTACTS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

COMMAND, ACTION = "spin", "fingers"


class Outcome(NamedTuple):
    """The state after the physics steps and what the task makes of it."""

    state: TorchBlindState
    rewards: dict[str, Tensor]
    conditions: dict[str, Tensor]
    metrics: dict[str, Tensor]


# --- Terms ----------------------------------------------------------------------------------------
class _Stateless:
    """JAXBL asks every custom term how to preserve its state. These have none."""

    def evaluation_context(self) -> AbstractContextManager[None]:
        return nullcontext()


@dataclass(frozen=True)
class SpinTerm(_Stateless):
    """Manager term that reads one named value, for example ``SpinTerm("rewards", "torque")``."""

    source: str
    name: str

    def __call__(self, env: ManagerBasedRlEnv) -> Tensor:
        command: SpinCommandTerm = env.command_manager.get_term(COMMAND)
        if self.source in ("actor", "critic"):
            return command.observed(self.source, self.name)
        return getattr(command.outcome(), self.source)[self.name]


@dataclass(frozen=True)
class RandomizeModel(_Stateless):
    """Reset event that gives every new episode its own pen and hand."""

    model_fields: ClassVar[tuple[str, ...]] = MODEL_FIELDS  # mjlab allocates them per environment.

    def __call__(self, env: ManagerBasedRlEnv, env_ids: Tensor) -> None:
        env.command_manager.get_term(COMMAND).randomize(env_ids)


@dataclass(frozen=True)
class AdvanceEvents(_Stateless):
    """Step event for a vanishing pen and for disturbance pulses."""

    def __call__(self, env: ManagerBasedRlEnv, env_ids: None) -> None:
        env.command_manager.get_term(COMMAND).advance_events()


# --- Command --------------------------------------------------------------------------------------
@dataclass(kw_only=True)
class SpinCommandTermCfg(CommandTermCfg):
    resampling_time_range: tuple[float, float] = NEVER  # ``TorchSpinCommands`` counts control steps itself.
    options: ReactiveOptions = field(default_factory=ReactiveOptions)

    def build(self, env: ManagerBasedRlEnv) -> SpinCommandTerm:
        return SpinCommandTerm(self, env)


class SpinCommandTerm(CommandTerm):
    """Angular velocity command, start grasp, events, blind observation history and all task terms.

    ``fixed_omega_cmd``, ``obs_noise`` and ``show_spin_axis`` may be changed between episodes, and ``set_omega_cmd``
    changes the commands of running ones.
    """

    cfg: SpinCommandTermCfg

    def __init__(self, cfg: SpinCommandTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        options, count, device = cfg.options, self.num_envs, self.device
        self.options, self.spec = options, options.resolve()
        spec = self.spec
        self.fixed_omega_cmd, self.obs_noise = options.fixed_omega_cmd, options.obs_noise
        self.show_spin_axis = options.show_spin_axis
        self.task = TorchReactiveTask(spec, device)
        self.commands = TorchSpinCommands(count, spec.command, device)
        if spec.command.cradle_bridge.max_bridge_fail_steps is not None:
            # mjlab builds its termination manager after the command manager, so the failure that only this command
            # can produce is declared here and logged as ``Episode_Termination/bridge_stuck``.
            env.cfg.terminations["bridge_stuck"] = TerminationTermCfg(func=SpinTerm("conditions", "bridge_stuck"))
        if spec.command.cradle_bridge.max_spin_stall_steps is not None:  # ``Episode_Termination/spin_stuck``.
            env.cfg.terminations["spin_stuck"] = TerminationTermCfg(func=SpinTerm("conditions", "spin_stuck"))
        self.locks = blind.TorchCommandLocks(self.commands)
        self.vanish = TorchVanishReappear(count, spec.vanish_reappear, device)
        self.pulses = TorchDisturbances(count, spec.dr.disturbance, device)
        self.history = blind.TorchProprioHistoryBuffer(count, spec.history, device)
        self.dr = TorchDRParams(count, spec.dr, device)
        self.randomizer = ModelRandomizer(env.sim) if spec.dr.enabled else None

        def integers(values) -> Tensor:
            return torch.tensor([int(value) for value in values], dtype=torch.long, device=device)

        model = env.sim.mj_model
        joints = [model.joint(f"{HAND}/{name}") for name in hand.JOINT_NAMES]
        pen_joint = model.joint(f"{PEN}/{PEN_JOINT_NAME}")
        active, passive = list(hand.ACTIVE_IN_FULL), list(hand.PASSIVE_IN_FULL)
        self._joint_qpos, dofs = integers(j.qposadr[0] for j in joints), integers(j.dofadr[0] for j in joints)
        self._active_qpos, self._passive_qpos, self._active_dofs = self._joint_qpos[active], self._joint_qpos[passive], dofs[active]
        self._pen_qpos = int(pen_joint.qposadr[0]) + torch.arange(7, device=device)
        self._pen_dofs = int(pen_joint.dofadr[0]) + torch.arange(6, device=device)
        self._pen_body = model.body(f"{PEN}/{PEN_BODY_NAME}").id
        self._fingertips = integers(model.site(f"{HAND}/{name}").id for name in hand.FINGERTIP_NAMES)
        self._actuators = integers(model.actuator(f"{HAND}/{name}").id for name in hand.ACTUATOR_NAMES)
        self._target_ids = integers(env.scene[HAND].find_joints(hand.ACTIVE_JOINT_NAMES, preserve_order=True)[0])
        links = [name.split("/")[-1] for name in env.scene[PEN_CONTACTS].primary_names]
        if set(links) != set(hand.HAND_CONTACT_LINK_NAMES) or len(links) != hand.NUM_HAND_CONTACT_LINKS:
            raise RuntimeError(f"Expected {hand.NUM_HAND_CONTACT_LINKS} hand contact links, got {links}")
        self._force_columns = integers(links.index(name) for name in hand.HAND_CONTACT_LINK_NAMES)
        self._distal_indices = integers(hand.DISTAL_CONTACT_INDICES)

        def constant(values) -> Tensor:
            return torch.as_tensor(values, dtype=torch.float32, device=device)

        self._palm_position, self._palm_quat = constant(hand.PALM_POS_W), constant(hand.PALM_QUAT_W)
        self._palm_rotation, self._x_axis = constant(hand.palm_rotation_w()), constant((1.0, 0.0, 0.0))
        self._conjugate = constant((1.0, -1.0, -1.0, -1.0))
        self.grasps = StartGrasps(**{name: constant(value) for name, value in vars(start_grasps(options)).items()})
        self.start_row = torch.zeros(count, dtype=torch.long, device=device)  # Start grasp of every episode.

        self._critic = {term.name: torch.zeros((count, term.dim), device=device) for term in blind.BLIND_CRITIC_OBSERVATIONS}
        self._current_proprio = torch.zeros((count, blind.BLIND_ACTOR_CURRENT_DIM), device=device)
        self._force = torch.zeros((count, hand.NUM_HAND_CONTACT_LINKS), device=device)  # Pen on all 16 hand links, last solved.
        self._pen_axis = torch.zeros((count, 3), device=device)  # At the previous control step.
        self._omega_ema = torch.zeros((count, 3), device=device)  # EMA of differentiated pen-axis rotation vector.
        self._fresh = torch.zeros(count, dtype=torch.bool, device=device)  # Reset since the last record.
        self._any_fresh = False  # Avoids a GPU synchronization per step.
        self._clear_cache()

    def _clear_cache(self) -> None:
        self._outcome: Outcome | None = None
        self._outcome_at = -1

    @property
    def command(self) -> Tensor:
        """Desired angular velocity in the palm frame (rad/s)."""
        return self.commands.omega

    def set_omega_cmd(
        self, omega_cmd: Sequence[float] | np.ndarray | Tensor | None, env_ids: Tensor | Sequence[int] | None = None, *, lock: bool = True
    ) -> None:
        """Follow another command (rad/s, palm frame) from the next step on. The episodes and their histories go on.

        ``omega_cmd`` is one command for all of ``env_ids``, or one per row. As in ``AllexReactiveGymEnv``, a ``lock``
        keeps it until another one is set, also in new episodes, and ``None`` removes the lock. ``fixed_omega_cmd``
        shows a lock of all rows on one command.
        """
        if omega_cmd is None:
            self.locks.release(env_ids)
            self.fixed_omega_cmd = None if env_ids is None else self.fixed_omega_cmd
            return
        fixed = self.locks.set(omega_cmd, env_ids, lock=lock)
        self.fixed_omega_cmd = self.fixed_omega_cmd if fixed is None else fixed
        self._refresh_command()

    def request_omega_cmd(self, omega_cmd, env_ids=None, *, via_cradle: bool = True) -> None:
        """Request a command for this episode, leaving existing locks intact."""
        self.locks.request(omega_cmd, env_ids, via_cradle=via_cradle)
        self._refresh_command()

    def _refresh_command(self) -> None:
        # The next observation that somebody reads shows the new commands immediately (zero RNG, pure read).
        self._current_proprio[:, -blind.BLIND_ACTOR_CMD_DIM :].copy_(self.commands.omega * blind.OMEGA_CMD_OBS_SCALE)
        self._critic["omega_cmd_palm"].copy_(self.commands.omega)
        self._critic["omega_err_palm"].copy_(_bound(self._omega_ema - self.commands.omega, -50.0, 50.0))

    @property
    def max_possible_return(self) -> float:
        return round(self._env.max_episode_length_s / self._env.step_dt) * self.task.max_step_reward

    # --- Resets and events ------------------------------------------------------------------------
    def randomize(self, env_ids: Tensor) -> None:
        self.dr.sample(env_ids)
        self.randomizer.write(env_ids, self.dr)

    def drive(self, target: Tensor) -> Tensor:
        """The motor controller closes its loop on the biased encoder, so it settles at ``target - bias``."""
        return torch.clamp(target - self.dr["encoder_bias_rad"], self.task.lower, self.task.upper)

    def _update_metrics(self) -> None:
        pass  # ``Outcome.metrics`` goes to the metrics manager, which also handles automatic resets.

    def _resample_command(self, env_ids: Tensor) -> None:
        """Start episodes. Only a reset gets here, because ``resampling_time_range`` never runs out."""
        self.locks.reset(env_ids, self.fixed_omega_cmd)
        self.vanish.reset(env_ids)
        self.pulses.reset(env_ids)
        self._omega_ema[env_ids] = 0.0
        self._write_grasp(env_ids)
        self._fresh[env_ids] = True
        self._any_fresh = True

    def _draw_starts(self, count: int) -> Tensor:
        grasps = len(self.grasps)
        if grasps == 1:  # Takes no random number, like the NumPy generator.
            return torch.zeros(count, dtype=torch.long, device=self.device)
        return torch.multinomial(self.grasps.sample_weights, count, replacement=True)

    def _write_grasp(self, env_ids: Tensor) -> None:
        """A start grasp at rest, with a slightly displaced pen."""
        options, count, data = self.options, len(env_ids), self._env.sim.data
        grasps, action = self.grasps, self._env.action_manager.get_term(ACTION)
        row = self.start_row[env_ids] = self._draw_starts(count)
        half, zero = 0.5 * uniform(-options.yaw_jitter_rad, options.yaw_jitter_rad, (count,), self.device), torch.zeros(count, device=self.device)
        quat = quat_mul(torch.stack((torch.cos(half), torch.sin(half), zero, zero), dim=1), grasps.pen_quat[row])
        pos = grasps.pen_pos[row] + uniform(-options.pos_jitter_m, options.pos_jitter_m, (count, 3), self.device)
        qpos, _ = self._pen_state(pos, quat, torch.zeros_like(pos), torch.zeros_like(pos))
        rows = env_ids[:, None]
        data.qvel[env_ids] = 0.0
        data.xfrc_applied[env_ids, self._pen_body] = 0.0
        data.qpos[rows, self._joint_qpos] = grasps.all_joint_pos[row]
        data.qpos[rows, self._pen_qpos] = qpos
        # Hold the grasp until the first action. The scene copies the targets to ctrl.
        action.start(env_ids, grasps.joint_pos[row], grasps.hold_action[row])
        target = self.drive(action.filtered)[env_ids]
        self._env.scene[HAND].set_joint_position_target(target, joint_ids=self._target_ids, env_ids=env_ids)

    def _pen_state(self, pos: Tensor, quat: Tensor, lin_vel: Tensor, ang_vel: Tensor) -> tuple[Tensor, Tensor]:
        """Coordinates of the free joint for a pen state in the palm frame."""
        rotation = self._palm_rotation.T
        qpos = torch.cat((self._palm_position + pos @ rotation, quat_mul(self._palm_quat.expand_as(quat), quat)), dim=1)
        # A free joint stores the angular velocity in the frame of the body.
        return qpos, torch.cat((lin_vel @ rotation, quat_apply(quat * self._conjugate, ang_vel)), dim=1)

    def advance_events(self, *, force_vanish: Tensor | None = None) -> None:
        """Move the pens that vanish or reappear and choose the wrenches of the next step."""
        state, data = self.outcome().state, self._env.sim.data
        if self.spec.vanish_reappear.enabled:
            self._place_pens(self.vanish.step(state.pen_quat_palm, force_vanish=force_vanish))
        if self.spec.dr.disturbance.enabled:
            force, torque = self.pulses.step(self.vanish.vanished).split(3, dim=1)
            rotation = self._palm_rotation.T
            data.xfrc_applied[:, self._pen_body] = torch.cat((force @ rotation, torque @ rotation), dim=1)

    def _place_pens(self, new: PenPlacement) -> None:
        data, moved = self._env.sim.data, new.moved[:, None]
        qpos, qvel = self._pen_state(new.pos, new.quat, new.lin_vel, new.ang_vel)
        data.qpos[:, self._pen_qpos] = torch.where(moved, qpos, data.qpos[:, self._pen_qpos])
        data.qvel[:, self._pen_dofs] = torch.where(moved, qvel, data.qvel[:, self._pen_dofs])
        self._force.masked_fill_(moved, 0.0)  # The contacts last solved belong to the old place.

    # --- Task terms -------------------------------------------------------------------------------
    def _contact_force(self) -> Tensor:
        return norm(self._env.scene[PEN_CONTACTS].data.force[:, self._force_columns], dim=2)

    def _read_state(self) -> TorchBlindState:
        data, action = self._env.sim.data, self._env.action_manager.get_term(ACTION)
        joint_pos, joint_vel = data.qpos[:, self._active_qpos], data.qvel[:, self._active_dofs]
        pen, speed, rotation = data.qpos[:, self._pen_qpos], data.qvel[:, self._pen_dofs], self._palm_rotation
        quat = torch.nn.functional.normalize(pen[:, 3:])
        torque = self.dr.kp * (data.ctrl[:, self._actuators] - joint_pos) - self.dr.kv * joint_vel
        return TorchBlindState(
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            joint_target=action.filtered,
            passive_joint_pos=data.qpos[:, self._passive_qpos],
            fingertip_pos_palm=(data.site_xpos[:, self._fingertips] - self._palm_position) @ rotation,
            fingertip_contact_force=self._force[:, self._distal_indices],
            pen_pos_palm=(pen[:, :3] - self._palm_position) @ rotation,
            pen_quat_palm=quat_mul((self._palm_quat * self._conjugate).expand_as(quat), quat),
            pen_axis_palm=quat_apply(quat, self._x_axis.expand(self.num_envs, 3)) @ rotation,
            pen_lin_vel_palm=speed[:, :3] @ rotation,
            pen_ang_vel_palm=quat_apply(quat, speed[:, 3:]) @ rotation,
            actuator_torque=torch.clamp(torque, -self.task.effort_limit, self.task.effort_limit),
            action=action.action,
            prev_action=action.prev_action,
            prev_prev_action=action.prev_prev_action,
            self_collisions=(self._env.scene[SELF_CONTACTS].data.found > 0).sum(dim=1),
            omega_cmd_palm=self.commands.omega,
            pen_omega_ema_palm=self._omega_ema.clone(),
            disturbance_wrench_palm=self.pulses.wrench,
            is_vanished=self.vanish.vanished,
            hand_link_contact_force=self._force,
        )

    def _tip_distance(self, state: TorchBlindState) -> Tensor:
        return self.task.fingertip_distance(state, self.dr.radius, self.dr.half_length)

    def outcome(self) -> Outcome:
        """Rewards, terminations and metrics of the current step, computed on first use."""
        env = self._env
        if self._outcome is None or self._outcome_at != env.common_step_counter:
            with wp.ScopedDevice(env.sim.wp_device):  # Refresh the fingertips at a tenth of the cost of forward().
                mjwarp.kinematics(env.sim.wp_model, env.sim.wp_data)
            self._force.copy_(self._contact_force())
            state = self._read_state()
            omega_inst = axis_rotation_vector(self._pen_axis, state.pen_axis_palm, self.spec.timing.control_dt)
            alpha = self.spec.reward.omega_ema_alpha
            updated = (1.0 - alpha) * self._omega_ema + alpha * omega_inst
            self._omega_ema.copy_(torch.where(self.vanish.vanished[:, None], self._omega_ema, updated))
            state = replace(state, pen_omega_ema_palm=self._omega_ema.clone())
            limit = round(env.max_episode_length_s / env.step_dt)
            spin_stuck = None
            if self.spec.command.cradle_bridge.max_spin_stall_steps is not None:  # Once per step, like the EMA above.
                spin_stuck = self.commands.update_spin_stall(state.pen_omega_ema_palm, suppressed=self.vanish.suppress_drop)
            terminated, truncated, conditions = self.task.terminations(
                state, env.episode_length_buf, limit, self.vanish.suppress_drop, bridge_stuck=self.commands.bridge_stuck,
                spin_stuck=spin_stuck,
            )
            conditions["time_out"] = truncated  # A failure wins over a truncation. mjlab would report both.
            rewards = self.task.reward_terms(
                state, self._tip_distance(state), self.vanish.vanished, failed=blind.penalized_failures(conditions)
            )
            reward = self.task.step_reward(rewards)
            travel = torch.atan2(
                norm(torch.linalg.cross(self._pen_axis, state.pen_axis_palm), dim=1),
                (self._pen_axis * state.pen_axis_palm).sum(dim=1),
            )
            ceiling = limit * self.task.max_step_reward
            spin = self.task.spin_metrics(state)
            self._log_spin_directions(state.omega_cmd_palm, spin["spin_rate_along_cmd"])
            metrics = {
                **spin,
                "pen_spin_rad": travel,
                "joint_vel_max_ratio": (state.joint_vel.abs() / self.task.velocity_limit).amax(dim=1),
                "episode_steps": torch.ones_like(travel),
                # The mean and the sum over the episode are the fractions of the Gymnasium backend.
                "reward_frac_of_max": reward / self.task.max_step_reward,
                "episode_return_frac_of_max": reward / ceiling,
                "max_possible_return": torch.full_like(travel, ceiling),
            }
            self._outcome = Outcome(state, rewards, conditions, {name: _finite(value) for name, value in metrics.items()})
            if self.spec.command.cradle_bridge.enabled:
                self._outcome.metrics["cradle_bridges_completed"] = self.commands.bridges_completed
            self._outcome_at = env.common_step_counter
        return self._outcome

    def _log_spin_directions(self, command: Tensor, rate: Tensor) -> None:
        """CCW and CW spin rates of this step, in ``extras["log"]`` next to the episode metrics.

        The metrics manager averages every row over its own episode, so it cannot average over the rows of one
        direction. JAXBL averages what these scalars show over the steps between two logs.
        """
        log = self._env.extras.setdefault("log", {})
        for name, value in self.task.spin_rates_by_direction(command, rate).items():
            log[f"Episode_Metrics/{name}"] = value

    # --- Observations -----------------------------------------------------------------------------
    def _update_command(self, env_ids: Tensor | None) -> None:
        """Runs after ``forward()``: for all environments in a step, for ``env_ids`` alone in a separate reset."""
        self._record(env_ids)

    def _record(self, env_ids: Tensor | None) -> None:
        """Store what the observations show. Only here do the history and the observation noise advance."""
        started = env_ids
        if env_ids is None and self._any_fresh:  # Reset automatically within this step.
            started = self._fresh.nonzero().flatten()
        if started is not None:
            self._force[started] = self._contact_force()[started]
        state = self._read_state()
        # A diverged state ends the episode, but its observation still reaches the replay buffer.
        # Sample noisy proprioception once so the blind Hold gate and actor share the exact same reading.
        bias = self.dr["encoder_bias_rad"]
        frame, current = self.task.actor_observations(
            state, bias, coupling_mode=self.options.coupling_mode, noisy=self.obs_noise
        )
        bridge = self.spec.command.cradle_bridge
        if env_ids is None:
            stable = is_pen_cradled_torch(state, bridge, frame=frame) if bridge.enabled else None
            # The state holds a view of commands.omega, updated in place before critic assembly.
            self.locks.step(~self._fresh, is_cradled=stable, fixed=self.fixed_omega_cmd)
            current[:, -blind.BLIND_ACTOR_CMD_DIM :].copy_(self.commands.omega * blind.OMEGA_CMD_OBS_SCALE)
        if bridge.enabled:
            self._env.extras["cradle_bridges_completed"] = self.commands.bridges_completed
        if env_ids is None:
            self.history.push(frame)
        if started is not None:
            self.history.reset(started, frame[started])
            self._fresh[started] = False
        if env_ids is None:
            self._any_fresh = False
        rows = slice(None) if env_ids is None else env_ids
        self._current_proprio[rows] = _finite(current[rows])
        critic = self.task.critic_terms(state, self._tip_distance(state), self.dr.encoded)
        for name, stored in self._critic.items():
            stored[rows] = _finite(critic[name][rows])
        self._pen_axis[rows] = state.pen_axis_palm[rows]  # A pen that was moved did not spin.

    def observed(self, group: str, name: str) -> Tensor:
        """Actor terms are complete. Critic terms still need the scale of their layout."""
        if group == "critic":
            return self._critic[name]
        if name == "proprio_history":
            return self.history.read_flat()
        if name == "current_proprio":
            return self._current_proprio
        raise KeyError(f"Unknown actor observation term {name!r}")

    # --- Rendering and evaluation -----------------------------------------------------------------
    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        """``ManagerBasedRlEnv.render`` calls this between updating the scene and drawing it."""
        super().debug_vis(visualizer)
        scene = getattr(visualizer, "_mjv_scene", None)  # Only the MuJoCo renderers have one, Viser does not.
        if not self.show_spin_axis or scene is None:
            return
        from ...viz.ghost import add_spin_axis_to_scene

        row = visualizer.env_idx
        origin = (self._env.sim.data.qpos[row, self._pen_qpos[:3]] - self._palm_position) @ self._palm_rotation
        add_spin_axis_to_scene(scene, origin.cpu().numpy(), self.commands.omega[row].cpu().numpy())

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        fresh, fixed = self._any_fresh, self.fixed_omega_cmd
        dr_model = (
            (*(getattr(self._env.sim.model, name)[:] for name in MODEL_FIELDS), self._env.sim.data.xfrc_applied[:])
            if self.randomizer is not None
            else ()
        )
        tensors = (
            self.time_left, self.command_counter, self.start_row, *self.commands.state, *self.locks.state,
            *self.vanish.state, *self.pulses.state, *self.dr.state, *dr_model,
            self.history._buf, *self._critic.values(), self._current_proprio, self._force,
            self._pen_axis, self._omega_ema, self._fresh,
        )  # fmt: skip
        with _preserved(tensors):
            try:
                yield
            finally:
                self._any_fresh, self.fixed_omega_cmd = fresh, fixed
                self._clear_cache()


# --- Action ---------------------------------------------------------------------------------------
@dataclass(kw_only=True)
class SpinActionTermCfg(ActionTermCfg):
    entity_name: str = HAND

    def build(self, env: ManagerBasedRlEnv) -> SpinActionTerm:
        return SpinActionTerm(self, env)


class SpinActionTerm(ActionTerm):
    """Filtered joint targets over the full range of motion, in ``ACTIVE_JOINT_NAMES`` order."""

    def __init__(self, cfg: SpinActionTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._command: SpinCommandTerm = env.command_manager.get_term(COMMAND)
        self._joint_ids = torch.tensor(self._entity.find_joints(hand.ACTIVE_JOINT_NAMES, preserve_order=True)[0], device=self.device)
        shape = (self.num_envs, self.action_dim)
        self.action, self.prev_action, self.prev_prev_action, self.filtered, self.target = torch.zeros((5, *shape), device=self.device)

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
        self.filtered.copy_(self._command.task.joint_target(self.action, self.filtered))
        self.target.copy_(self._command.drive(self.filtered))

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self.target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Tensor | slice | None = None) -> None:
        """Nothing to do yet: mjlab resets the command after the actions, and only then is the start grasp known."""

    def start(self, env_ids: Tensor, joint_pos: Tensor, hold_action: Tensor) -> None:
        """New episodes whose hands are at ``joint_pos`` and stay there under ``hold_action``."""
        for history in (self.action, self.prev_action, self.prev_prev_action):
            history[env_ids] = hold_action
        self.filtered[env_ids] = joint_pos

    def evaluation_context(self) -> AbstractContextManager[None]:
        return _preserved((self.action, self.prev_action, self.prev_prev_action, self.filtered, self.target))
