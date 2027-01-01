"""Blind reactive spin commands, dilated proprioception history and per-episode state."""

from dataclasses import asdict

import numpy as np
import torch
from isaaclab.managers import CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul

from allex_pen_spin.backends.gym_env.reactive_tasks import (
    ReactiveOptions,
    start_grasps,
)
from allex_pen_spin.backends.mjlab_env.reactive_torch_task import (
    TorchDisturbances,
    TorchReactiveTask,
    TorchSpinCommands,
    TorchVanishReappear,
    is_pen_cradled_torch,
)
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.blind_spec import (
    BLIND_ACTOR_CMD_DIM,
    BLIND_ACTOR_CURRENT_DIM,
    BLIND_DEFAULT_HISTORY_LEN,
    OMEGA_CMD_OBS_SCALE,
    TILTED_3D_SPIN_CMD,
    BlindActionSpec,
    BlindRewardSpec,
    CradleBridgeSpec,
    SpinCommandSpec,
    TorchCommandLocks,
    TorchProprioHistoryBuffer,
    joint_pos_to_affine_action,
)
from allex_pen_spin.core.dr_spec import (
    DR_PRIVILEGED_DIM,
    NOMINAL_DR,
    DisturbancePulseSpec,
    PenSpinDRSpec,
    sample_dr_params,
)

from .commands import HandCommand
from .spin_dr import resample_physics
from .spin_mdp import state


class SpinCommandTerm(HandCommand):
    """Reset physics only at episode boundaries. Command changes have their own clock."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        self.rng = np.random.default_rng(env.cfg.seed)
        options = ReactiveOptions(
            history_len=cfg.history_len,
            cmd_spec=cfg.cmd_spec,
            action_spec=cfg.action_spec,
            init_grasp_pool=cfg.init_grasp_pool,
            grasp_exclude_prefixes=cfg.grasp_exclude_prefixes,
            grasp_include_clips=cfg.grasp_include_clips,
            grasp_source_shares=cfg.grasp_source_shares,
            dr_spec=cfg.dr_spec,
            fixed_omega_cmd=cfg.fixed_omega_cmd,
            enable_vanish_reappear=cfg.enable_vanish_reappear,
            coupling_mode="linear",
        )
        spec = options.resolve()
        self.task = TorchReactiveTask(spec, self.device)
        self.tracker = TorchSpinCommands(n, spec.command, self.device)
        self.locks = TorchCommandLocks(self.tracker)
        self.omega_cmd_palm = self.tracker.omega
        self.history = TorchProprioHistoryBuffer(n, spec.history, self.device)
        self.current_proprio = torch.zeros((n, BLIND_ACTOR_CURRENT_DIM), device=self.device)
        self.previous_axis = torch.zeros_like(self.command)
        self.omega_ema = torch.zeros_like(self.command)
        self.default_action = self.tensor(joint_pos_to_affine_action(hand.DEFAULT_JOINT_POS))
        self.default_q = self.task.default_joint_pos
        passive = hand.eval_coupled_joints(hand.DEFAULT_JOINT_POS, "linear")
        self.ready_joints = torch.cat((self.default_q, self.tensor(passive)))
        self.ready_pos = self.task.ready_pen_pos
        self.ready_quat = torch.nn.functional.normalize(self.tensor(hand.READY_PEN_QUAT_PALM), dim=0)
        self.grasp_pool = None
        if cfg.init_grasp_pool:
            # The USDs use linear coupling on both engines. Cache in self.joints
            # order (active, then passive) so resets only gather rows on device.
            grasps = start_grasps(options)
            order = hand.ACTIVE_IN_FULL + hand.PASSIVE_IN_FULL
            self.grasp_pool = (
                self.tensor(grasps.all_joint_pos[:, order]),
                self.tensor(grasps.pen_pos),
                torch.nn.functional.normalize(self.tensor(grasps.pen_quat), dim=1),
                self.tensor(grasps.hold_action),
            )
            self.grasp_weights = self.tensor(grasps.sample_weights)
        self.kp, self.kv = self.tensor(hand.KP.copy()).repeat(n, 1), self.tensor(hand.KV.copy()).repeat(n, 1)
        self.bias = torch.zeros_like(self.kp)
        self.dr_params = sample_dr_params(NOMINAL_DR, n)
        self.radius = self.tensor(self.dr_params.pen_radius_m)
        self.half_length = self.tensor(self.dr_params.length_m * 0.5)
        self.dr_encoded = torch.zeros(n, DR_PRIVILEGED_DIM, device=self.device)
        self.vanish = TorchVanishReappear(n, spec.vanish_reappear, self.device)
        self.pulses = TorchDisturbances(n, spec.dr.disturbance, self.device)
        self.moved = torch.zeros_like(self.vanish.vanished)
        self.active_rows = torch.ones_like(self.moved)
        self.time_step = torch.zeros_like(self.command_counter)
        self.cum_reward = torch.zeros_like(self.time_left)
        self.max_step_reward = cfg.reward_spec.max_step_reward(env.step_dt)
        self.metrics = {
            key: torch.zeros_like(self.cum_reward)
            for key in (
                "omega_err_rad_s",
                "spin_rate_along_cmd",
                "pen_spin_rad",
                "joint_vel_max_ratio",
                "reward_frac_of_max",
                "episode_return_frac_of_max",
                "max_possible_return",
            )
        }
        if spec.command.cradle_bridge.enabled:
            self.metrics["cradle_bridges_completed"] = torch.zeros_like(self.cum_reward)
        self.outcome = None
        self._recorded = False
        self._just_reset = None

    @property
    def command(self):
        return self.omega_cmd_palm

    def set_omega_cmd(self, omega_cmd, env_ids=None, *, lock=True):
        """Follow another command (rad/s, palm frame) from the next step on. The episodes and their histories go on.

        ``omega_cmd`` is one command for all of ``env_ids``, or one per row. As in the other backends, a ``lock``
        keeps it until another one is set, also in new episodes, and ``None`` removes the lock. A lock of all rows
        on one command is ``cfg.fixed_omega_cmd``. Observations read the command itself.
        """
        if omega_cmd is None:
            self.locks.release(env_ids)
            if env_ids is None:
                self.cfg.fixed_omega_cmd = None
            return
        fixed = self.locks.set(omega_cmd, env_ids, lock=lock)
        if fixed is not None:
            self.cfg.fixed_omega_cmd = fixed
        self.current_proprio[:, -BLIND_ACTOR_CMD_DIM:].copy_(self.command * OMEGA_CMD_OBS_SCALE)

    def request_omega_cmd(self, omega_cmd, env_ids=None, *, via_cradle=True):
        """Request a change during this episode, leaving the reset command intact."""
        self.locks.request(omega_cmd, env_ids, via_cradle=via_cradle)
        self.current_proprio[:, -BLIND_ACTOR_CMD_DIM:].copy_(self.command * OMEGA_CMD_OBS_SCALE)

    def draw_starts(self, count):
        return torch.multinomial(self.grasp_weights, count, replacement=True)

    def drive(self, target, ids=slice(None)):
        # The servo closes its loop on the biased encoder. Tracking error in
        # the privileged observation still uses the unbiased physical angle.
        return (target - self.bias[ids]).clamp(self.task.lower, self.task.upper)

    def begin_step(self):
        # A teleport invalidates only the previous contact report. Physics will
        # produce fresh measurements before the next observation is read.
        self.moved.zero_()

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
            env_ids = all_ids if env_ids is None else all_ids[env_ids]
        # A terminal transition reaches reset before CommandManager.compute.
        self._update_metrics()
        summary = super().reset(env_ids)
        self._env.extras["log"].update({f"Episode_Metrics/{k}": v for k, v in summary.items()})
        return summary

    def _write_pen(self, ids, pos, quat, velocity=None):
        # Pool and ready poses are wxyz. reference_pose_w converts to Isaac's xyzw.
        self.previous_axis[ids] = quat_apply(quat.roll(-1, -1), self.x_axis.expand_as(pos))
        pose = self.reference_pose_w({"pen_pos_palm": pos, "pen_quat_palm": quat}, ids)
        if velocity is None:
            velocity = pose.new_zeros((len(ids), 6))
        self.pen.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.pen.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)

    def _resample_command(self, env_ids):
        ids = env_ids.int()
        n = len(ids)
        if self.outcome is not None:
            self._just_reset = ids
            self.active_rows[ids] = False
        self.time_step[ids] = 0
        self.cum_reward[ids] = 0
        self.metrics["max_possible_return"][ids] = self._env.max_episode_length * self.max_step_reward
        self.vanish.reset(ids)
        self.pulses.reset(ids)
        self.moved[ids] = False
        self.omega_ema[ids] = 0.0
        self.locks.reset(ids, self.cfg.fixed_omega_cmd)
        resample_physics(self, ids)

        action = self._env.action_manager.get_term("fingers")
        if self.grasp_pool is None:
            q = self.ready_joints.repeat(n, 1)
            pos, quat = self.ready_pos.repeat(n, 1), self.ready_quat.repeat(n, 1)
        else:
            rows = self.draw_starts(n)
            q, pos, quat, hold = (values[rows] for values in self.grasp_pool)
            # The action manager already reset these rows before the command
            # manager sampled the grasp. Replace its warm start before observing.
            action.reset(ids, initial_target=q[:, : hand.NUM_ACTIVE], hold=hold)
        self.hand.write_joint_position_to_sim_index(position=q, joint_ids=self.joints, env_ids=ids)
        self.hand.write_joint_velocity_to_sim_index(
            velocity=torch.zeros_like(q), joint_ids=self.joints, env_ids=ids
        )
        drive = self.drive(q[:, : hand.NUM_ACTIVE], ids)
        action.drive[ids] = drive
        self.hand.set_joint_position_target_index(target=drive, joint_ids=self.active, env_ids=ids)
        if self.cfg.pos_jitter_m:
            pos.add_(torch.empty_like(pos).uniform_(-1, 1) * self.cfg.pos_jitter_m)
        if self.cfg.yaw_jitter_rad:
            yaw = pos.new_empty(n).uniform_(-1, 1) * self.cfg.yaw_jitter_rad
            rot = quat_from_angle_axis(yaw, self.x_axis.expand_as(pos))
            quat = quat_mul(rot, quat.roll(-1, -1)).roll(1, -1)
        self._write_pen(ids, pos, quat)
        initial = state(self._env, self)
        frame, current = self.task.actor_observations(
            initial, self.bias, coupling_mode="linear", noisy=self.cfg.obs_noise
        )
        self.history.reset(ids, frame[ids])
        self.current_proprio[ids] = current[ids]

    def _advance_events(self):
        """Move the pen and select the next step's wrench after scoring the current transition."""
        if self.cfg.enable_vanish_reappear:
            event = self.vanish.step(self.outcome.state.pen_quat_palm)
            self.moved.copy_(event.moved & self.active_rows)
            ids = self.moved.nonzero().flatten().int()
            if len(ids):
                velocity = torch.cat([v[ids] @ self.rotation.T for v in (event.lin_vel, event.ang_vel)], 1)
                self._write_pen(ids, event.pos[ids], event.quat[ids], velocity)
            if self._just_reset is not None:
                self.vanish.reset(self._just_reset)
        if self.pulses.spec.enabled:
            wrench = self.pulses.step(self.vanish.vanished | ~self.active_rows)
            self.pen.permanent_wrench_composer.set_forces_and_torques_index(
                forces=(wrench[:, :3] @ self.rotation.T)[:, None],
                torques=(wrench[:, 3:] @ self.rotation.T)[:, None],
                is_global=True,
            )

    def _update_metrics(self):
        if self.outcome is None or self._recorded:
            return
        self._recorded = True
        self.time_step.add_(1)
        self.cum_reward.add_(self._env.reward_buf)
        metrics, step = self.metrics, self.outcome
        for key, value in self.task.spin_metrics(step.state).items():
            metrics[key].add_((torch.nan_to_num(value) - metrics[key]) / self.time_step)
        metrics["pen_spin_rad"].add_(step.travel)
        self.previous_axis.copy_(step.state.pen_axis_palm)
        torch.maximum(metrics["joint_vel_max_ratio"], step.velocity_ratio, out=metrics["joint_vel_max_ratio"])
        metrics["reward_frac_of_max"].copy_(self.cum_reward / (self.time_step * self.max_step_reward))
        metrics["episode_return_frac_of_max"].copy_(self.cum_reward / metrics["max_possible_return"])

    def _update_command(self):
        if self.outcome is None:
            return
        if self._just_reset is None:
            self.history.push(self.outcome.frame)
            self.current_proprio.copy_(self.outcome.current)
        else:
            ids = self.active_rows.nonzero().flatten()
            self.history.push(self.outcome.frame[ids], ids)
            self.current_proprio[ids] = self.outcome.current[ids]
        self._advance_events()
        bridge = self.tracker.spec.cradle_bridge
        stable = None
        if bridge.enabled:
            stable = is_pen_cradled_torch(self.outcome.state, bridge, frame=self.outcome.frame)
        self.locks.step(self.active_rows, is_cradled=stable, fixed=self.cfg.fixed_omega_cmd)
        if bridge.enabled:
            self.metrics["cradle_bridges_completed"].copy_(self.tracker.bridges_completed)
        self.current_proprio[:, -BLIND_ACTOR_CMD_DIM:].copy_(self.command * OMEGA_CMD_OBS_SCALE)
        self.active_rows.fill_(True)
        self._just_reset = None
        self._recorded = False
        self.outcome = None


@configclass
class SpinCommandCfg(CommandTermCfg):
    class_type: type = SpinCommandTerm
    # CommandManager handles episode resets. TorchSpinCommands handles the
    # separate integer countdown, which never resets the hand or history.
    resampling_time_range: tuple[float, float] = (1.0e8, 1.0e8)
    history_len: int = BLIND_DEFAULT_HISTORY_LEN
    fixed_omega_cmd: tuple[float, float, float] | None = None
    # Isaac's configclass recursively calls setattr on nested dataclasses,
    # including frozen ones. Store only plain values in the config tree.
    cmd_params: dict = asdict(TILTED_3D_SPIN_CMD)
    action_params: dict = asdict(BlindActionSpec())
    dr_params: dict = asdict(NOMINAL_DR)
    init_grasp_pool: bool = True
    grasp_exclude_prefixes: tuple[str, ...] = ()
    grasp_include_clips: tuple[str, ...] | None = None
    grasp_source_shares: tuple[tuple[str, float], ...] | None = None
    obs_noise: bool = True
    pos_jitter_m: float = 0.0
    yaw_jitter_rad: float = 0.0
    enable_vanish_reappear: bool = False

    @property
    def cmd_spec(self):
        params = dict(self.cmd_params)
        if isinstance(params.get("cradle_bridge"), dict):
            params["cradle_bridge"] = CradleBridgeSpec(**params["cradle_bridge"])
        return SpinCommandSpec(**params)

    @cmd_spec.setter
    def cmd_spec(self, value):
        self.cmd_params = asdict(value)

    @property
    def action_spec(self):
        return BlindActionSpec(**self.action_params)

    @action_spec.setter
    def action_spec(self, value):
        self.action_params = asdict(value)

    @property
    def dr_spec(self):
        params = dict(self.dr_params)
        params["disturbance"] = DisturbancePulseSpec(**params["disturbance"])
        return PenSpinDRSpec(**params)

    @dr_spec.setter
    def dr_spec(self, value):
        self.dr_params = asdict(value)

    @property
    def reward_spec(self):
        return BlindRewardSpec()
