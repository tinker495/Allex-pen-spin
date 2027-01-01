"""Batched reference state initialization, motion clock and DR for Isaac Lab Mimic."""

import math
from dataclasses import asdict

import numpy as np
import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_mul

# These modules are simulator-free. Share the clip selection, sampler,
# reference gathers and tensor equations with the other backends.
from allex_pen_spin.backends.gym_env.resources import load_library, load_start_states
from allex_pen_spin.backends.mjlab_env.reactive_torch_task import TorchDisturbances
from allex_pen_spin.backends.mjlab_env.torch_task import (
    TorchEvaluationStarts,
    TorchMotionLibrary,
    TorchStartSampler,
    TorchStartStates,
    TorchTask,
)
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.dr_spec import (
    DR_PRIVILEGED_DIM,
    NOMINAL_DR,
    DisturbancePulseSpec,
    EpisodeDRParams,
    PenSpinDRSpec,
    encode_dr_privileged,
    sample_dr_params,
)
from allex_pen_spin.core.task_spec import ACTOR_OBSERVATIONS, DEFAULT_TASK


class HandCommand(CommandTerm):
    """Canonical ALLEX indices and transforms shared by Mimic and Blind commands."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.hand, self.pen = env.scene["hand"], env.scene["pen"]

        def indices(names, finder):
            ids, _ = finder(list(names), preserve_order=True)
            return torch.tensor(ids, device=self.device, dtype=torch.int32)

        self.active = indices(hand.ACTIVE_JOINT_NAMES, self.hand.find_joints)
        self.passive = indices(hand.PASSIVE_JOINT_NAMES, self.hand.find_joints)
        self.joints = torch.cat((self.active, self.passive))
        self.tips = indices(hand.FINGERTIP_NAMES, self.hand.find_bodies)
        self.distal_contact_idx = torch.tensor(
            hand.DISTAL_CONTACT_INDICES, device=self.device, dtype=torch.long
        )

        self.palm = env.scene.env_origins + self.tensor(hand.PALM_POS_W)
        self.rotation = self.tensor(hand.palm_rotation_w())
        self.x_axis = self.tensor([1, 0, 0])
        self.orientation = self.tensor(hand.PALM_QUAT_W).roll(-1)

    def tensor(self, data):
        return torch.as_tensor(data, device=self.device, dtype=torch.float32)

    def reference_pose_w(self, ref, ids=slice(None)):
        """World pose in Isaac's xyzw convention, shared by resets and visual targets."""
        pos = self.palm[ids] + ref["pen_pos_palm"] @ self.rotation.T
        quat = ref["pen_quat_palm"].roll(-1, dims=-1)
        return torch.cat((pos, quat_mul(self.orientation.expand_as(quat), quat)), 1)


class PenSpinCommandTerm(HandCommand):
    """Hold a signed frame counter per row, with optional DR Mimic. An episode tracks one clip."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        lib = load_library(
            cfg.clip_names,
            coupling_mode="linear",
            fixed_clip=cfg.fixed_clip,
            fixed_start_frame=cfg.fixed_start_frame,
            clip_dir=cfg.clip_dir,
        )
        if not math.isclose(lib.dt, env.step_dt):
            raise ValueError("The control interval must match the reference clips")
        n = self.num_envs
        self.rng = np.random.default_rng(getattr(getattr(env, "cfg", None), "seed", None))
        self.library = TorchMotionLibrary(lib, self.device)
        self.starts = TorchStartStates(load_start_states(lib, cfg.start_states), self.device)
        self._evaluation = None
        self.task = TorchTask(DEFAULT_TASK, self.device)
        self.sampler = TorchStartSampler(lib.lengths, lib.dt, DEFAULT_TASK.sampling, self.device)
        self.dr_spec = cfg.dr_spec
        self.dr_params = sample_dr_params(NOMINAL_DR, n)
        self.dr_encoded = torch.zeros((n, DR_PRIVILEGED_DIM), device=self.device)
        self.kp = self.tensor(hand.KP.copy()).repeat(n, 1)
        self.kv = self.tensor(hand.KV.copy()).repeat(n, 1)
        self.bias = torch.zeros_like(self.kp)
        self.radius = self.tensor(self.dr_params.pen_radius_m)
        self.half_length = self.tensor(self.dr_params.length_m * 0.5)
        self.pulses = TorchDisturbances(n, self.dr_spec.disturbance, self.device)
        self.disturbance_wrench = self.pulses.wrench

        self.max_clip_returns = (self.library.lengths - 1) * self.task.max_step_reward

        self.clip_ids = torch.zeros(n, dtype=torch.long, device=self.device)
        self.time_step = torch.zeros_like(self.clip_ids)
        self.start_steps = torch.zeros_like(self.clip_ids)
        self.episodes = torch.zeros_like(self.clip_ids)
        self.pending = torch.zeros_like(self.clip_ids, dtype=torch.bool)
        self.cum_reward = torch.zeros(n, device=self.device)
        self.metrics = {
            name: torch.zeros_like(self.cum_reward)
            for name in ("reward_frac_of_max", "clip_return_frac_of_max", "max_possible_return")
        }
        self.outcome = None
        self.noise = torch.cat([self.tensor(t.noise).expand(t.dim) * t.scale for t in ACTOR_OBSERVATIONS])

    def target_joint_pos(self):
        return self.library.lookup(self.clip_ids, self.time_step + 1)["joint_pos"]

    def drive(self, target, ids=slice(None)):
        """Close the servo on biased encoders when DR Mimic is active."""
        if not self.dr_spec.enabled:
            return target
        return (target - self.bias[ids]).clamp(self.task.lower, self.task.upper)

    def _resample_dr(self, env_ids):
        if not self.dr_spec.enabled:
            return
        from . import spin_dr

        ids = env_ids.long()
        live_sim = hasattr(self.hand, "write_joint_stiffness_to_sim_index")
        newton = getattr(self.hand.data, "__backend_name__", "newton") == "newton"
        params: EpisodeDRParams = sample_dr_params(self.dr_spec, len(ids), self.rng)
        if live_sim and not newton:
            params = spin_dr._physx_params(params, self.dr_spec)
        self.dr_params = self.dr_params.replace_envs(ids.cpu().numpy(), params)
        self.dr_encoded[ids] = self.tensor(encode_dr_privileged(params, self.dr_spec))
        self.half_length[ids] = self.tensor(params.length_m * 0.5)
        self.radius[ids] = self.tensor(params.pen_radius_m)
        self.bias[ids] = self.tensor(params.encoder_bias_rad)
        kp, kv = self.tensor(params.effective_kp), self.tensor(params.effective_kv)
        self.kp[ids], self.kv[ids] = kp, kv
        if not live_sim:
            return
        joint_args = {"joint_ids": self.active, "env_ids": env_ids}
        self.hand.write_joint_stiffness_to_sim_index(stiffness=kp, **joint_args)
        self.hand.write_joint_damping_to_sim_index(damping=kv, **joint_args)
        self.hand.write_joint_armature_to_sim_index(armature=self.tensor(params.effective_armature), **joint_args)
        self.pen.set_masses_index(masses=self.tensor(params.mass_kg)[:, None], env_ids=env_ids)
        inertia = torch.diag_embed(self.tensor(params.pen_inertia_diag)).reshape(len(ids), 1, 9)
        self.pen.set_inertias_index(inertias=inertia, env_ids=env_ids)
        com = torch.zeros((len(ids), 1, 3), device=self.device)
        com[:, 0, 0] = self.tensor(params.com_axial_m)
        apply = spin_dr._newton if newton else spin_dr._physx
        apply(
            self,
            env_ids,
            params,
            com,
            self.tensor(params.effective_frictionloss),
            self.tensor(params.effective_damping),
        )

    @property
    def command(self):
        ref = self.library.reference(self.clip_ids, self.time_step)
        return torch.cat((ref.joint_pos, ref.pen_pos_palm, ref.pen_axis_palm), 1)

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            rows = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)
            env_ids = rows if env_ids is None else rows[env_ids]
        # Isaac resets finished rows before CommandManager.compute. Include
        # their terminal reward here, then clear pending during resampling.
        if hasattr(self._env, "reward_buf"):
            self._accumulate(env_ids)
        summary = super().reset(env_ids)
        # In addition to Isaac's Metrics/motion/*, use the same log namespace
        # as the Gym and mjlab adapters.
        self._env.extras["log"].update({f"Episode_Metrics/{k}": v for k, v in summary.items()})
        return summary

    def _resample_command(self, env_ids):
        # A step-triggered reset precedes CommandManager.compute. Explicit
        # resets have no in-flight action and must not count as trials.
        ids = env_ids.long()
        self.sampler.record(
            self.clip_ids[ids],
            self.start_steps[ids],
            self.time_step[ids] + 1,
            self._env.termination_manager.terminated[ids],
            self.pending[ids],
        )
        if self.cfg.fixed_start_frame is not None:
            clips = self.episodes[ids] % self.library.num_clips
            steps = torch.full_like(clips, self.cfg.fixed_start_frame)
            self.episodes[ids] += 1
        elif self._evaluation is not None:
            clips, steps = self._evaluation.sample(ids)
        else:
            clips, steps = self.sampler.sample(len(ids))
        steps, start = self.starts.choose(clips, steps)
        self.clip_ids[ids], self.start_steps[ids], self.time_step[ids] = clips, steps, steps
        self.pending[ids] = False
        self.cum_reward[ids] = 0
        # As in Gym and mjlab this is always the frame-zero ceiling, even for
        # a mid-clip start or an initial hold.
        self.metrics["max_possible_return"][ids] = self.max_clip_returns[clips]
        self.outcome = None
        if self.dr_spec.enabled:
            self.pulses.reset(ids)
            self._resample_dr(env_ids)
        q = torch.cat((start["joint_pos"], start["passive_joint_pos"]), 1)
        qd = torch.cat((start["joint_vel"], start["passive_joint_vel"]), 1)
        drive_active = self.drive(start["joint_target"], ids)
        q_target = torch.cat((drive_active, start["passive_joint_pos"]), 1)
        self.hand.write_joint_position_to_sim_index(position=q, joint_ids=self.joints, env_ids=env_ids)
        self.hand.write_joint_velocity_to_sim_index(velocity=qd, joint_ids=self.joints, env_ids=env_ids)
        self.hand.set_joint_position_target_index(target=q_target, joint_ids=self.joints, env_ids=env_ids)
        action_manager = getattr(self._env, "action_manager", None)
        if action_manager is not None:
            # Isaac resets the action terms before the commands.
            fingers = action_manager.get_term("fingers")
            if fingers is not None and hasattr(fingers, "target"):
                fingers.start(ids, start)

        pose = self.reference_pose_w(start, ids)
        vel = torch.cat([start[k] @ self.rotation.T for k in ("pen_lin_vel_palm", "pen_ang_vel_palm")], 1)
        self.pen.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.pen.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)

    def start_evaluation(self):
        """Start the coming episodes from ``evaluation_start``. Isaac evaluates in an environment of its own."""
        self._evaluation = TorchEvaluationStarts(self.library.lengths, self.num_envs)

    def begin_step(self):
        # Tick before recording this step's finished episodes, as in Gym and mjlab.
        self.sampler.tick()
        self.pending.fill_(True)
        self.outcome = None

    def _accumulate(self, ids):
        # Count actual transitions, even with randomized episode_length_buf
        # or a negative start frame. An explicit reset has no pending reward.
        pending = self.pending[ids]
        total = self.cum_reward[ids] + self._env.reward_buf[ids] * pending
        self.cum_reward[ids] = total
        starts = self.start_steps[ids]
        steps = self.time_step[ids] - starts + pending
        self.metrics["reward_frac_of_max"][ids] = total / (steps.clamp_min(1) * self.task.max_step_reward)
        self.metrics["clip_return_frac_of_max"][ids] = total / self.metrics["max_possible_return"][ids]

    def _update_metrics(self):
        self._accumulate(slice(None))

    def _update_command(self):
        running = self.pending.clone()
        self.time_step.add_(self.pending)
        self.pending.zero_()
        if self.dr_spec.enabled and self.pulses.spec.enabled:
            wrench = self.pulses.step(~running)
            composer = getattr(self.pen, "permanent_wrench_composer", None)
            if composer is not None:
                composer.set_forces_and_torques_index(
                    forces=(wrench[:, :3] @ self.rotation.T)[:, None],
                    torques=(wrench[:, 3:] @ self.rotation.T)[:, None],
                    is_global=True,
                )
        self.outcome = None


@configclass
class PenSpinCommandCfg(CommandTermCfg):
    class_type: type = PenSpinCommandTerm
    resampling_time_range: tuple[float, float] = (1.0e8, 1.0e8)
    clip_names: str | tuple[str, ...] | None = None
    clip_dir: str | None = None
    fixed_clip: int | str | None = None
    fixed_start_frame: int | None = None
    start_states: str | None = None
    obs_noise: bool = True
    # Store plain dicts in Isaac's configclass tree (matches SpinCommandCfg).
    dr_params: dict = asdict(NOMINAL_DR)

    @property
    def dr_spec(self):
        params = dict(self.dr_params)
        params["disturbance"] = DisturbancePulseSpec(**params["disturbance"])
        return PenSpinDRSpec(**params)

    @dr_spec.setter
    def dr_spec(self, value):
        self.dr_params = asdict(value)
