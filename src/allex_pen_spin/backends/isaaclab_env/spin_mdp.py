"""Isaac state extraction and stateless wrappers for the shared Torch blind spin task."""

from dataclasses import replace
from typing import NamedTuple

import torch
from isaaclab.utils.math import quat_conjugate, quat_mul

from allex_pen_spin.backends.mjlab_env.reactive_torch_task import (
    TorchBlindState,
    axis_rotation_vector,
)
from allex_pen_spin.core.blind_spec import BLIND_CRITIC_OBSERVATIONS, penalized_failures

from .mdp import contact_forces, fingertips, hand_link_contact_forces, pen_pose


class Outcome(NamedTuple):
    state: TorchBlindState
    rewards: dict
    conditions: dict
    frame: torch.Tensor
    current: torch.Tensor
    travel: torch.Tensor
    velocity_ratio: torch.Tensor


def _finite(x):
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def state(env, m):
    fingers = env.action_manager.get_term("fingers")
    q = m.hand.data.joint_pos.torch[:, m.active]
    dq = m.hand.data.joint_vel.torch[:, m.active]
    effort = m.task.effort_limit
    tau = (m.kp * (fingers.drive - q) - m.kv * dq).clamp(-effort, effort)
    pos, axis = pen_pose(m)
    quat_w = m.pen.data.root_link_pose_w.torch[:, 3:]
    quat = quat_mul(quat_conjugate(m.orientation.expand_as(quat_w)), quat_w).roll(1, -1)
    vel = m.pen.data.root_com_vel_w.torch
    other, _ = contact_forces(env)
    link_forces = hand_link_contact_forces(env)
    if m.cfg.enable_vanish_reappear:
        link_forces = link_forces.masked_fill(m.moved[:, None], 0)
    forces = link_forces[:, m.distal_contact_idx]
    return TorchBlindState(
        joint_pos=q,
        joint_vel=dq,
        joint_target=fingers.target,
        passive_joint_pos=m.hand.data.joint_pos.torch[:, m.passive],
        fingertip_pos_palm=fingertips(m),
        fingertip_contact_force=forces,
        pen_pos_palm=pos,
        pen_quat_palm=quat,
        pen_axis_palm=torch.nn.functional.normalize(axis, dim=1),
        pen_lin_vel_palm=vel[:, :3] @ m.rotation,
        pen_ang_vel_palm=vel[:, 3:] @ m.rotation,
        actuator_torque=tau,
        action=fingers.action,
        prev_action=fingers.prev_action,
        prev_prev_action=fingers.prev_prev_action,
        self_collisions=(other.norm(dim=-1) > 1e-5).sum(-1),
        omega_cmd_palm=m.command,
        pen_omega_ema_palm=m.omega_ema.clone(),
        disturbance_wrench_palm=m.pulses.wrench,
        is_vanished=m.vanish.vanished,
        hand_link_contact_force=link_forces,
    )


def policy(env):
    m = env.command_manager.get_term("spin")
    if m.outcome is None:
        history = m.history.read_flat()
        current = m.current_proprio
    else:
        # Terminal reads precede command advancement. Preview the pending step's
        # dilated taps and current blind extras (with already sampled noise),
        # without mutating the ring buffer or drawing fresh RNG.
        buf = torch.cat((m.history.read()[:, 1:, :], m.outcome.frame.unsqueeze(1)), dim=1)
        history = buf.index_select(1, m.history._tap_indices).reshape(m.num_envs, m.history.flat_dim)
        current = m.outcome.current
    return _finite(torch.cat((history, current), dim=1))


def critic(env):
    m = env.command_manager.get_term("spin")
    current = state(env, m)
    dist = m.task.fingertip_distance(current, m.radius, m.half_length)
    values = m.task.critic_terms(current, dist, m.dr_encoded, is_vanished=m.vanish.vanished)
    return _finite(torch.cat([values[t.name] * t.scale for t in BLIND_CRITIC_OBSERVATIONS], dim=1))


def _outcome(env):
    m = env.command_manager.get_term("spin")
    if m.outcome is None:
        current = state(env, m)
        axis = current.pen_axis_palm
        omega_inst = axis_rotation_vector(m.previous_axis, axis, env.step_dt)
        alpha = m.task.spec.reward.omega_ema_alpha
        frozen = m.vanish.vanished | m.moved
        updated = (1.0 - alpha) * m.omega_ema + alpha * omega_inst
        m.omega_ema.copy_(torch.where(frozen[:, None], m.omega_ema, updated))
        current = replace(current, pen_omega_ema_palm=m.omega_ema.clone())
        dist = m.task.fingertip_distance(current, m.radius, m.half_length)
        spin_stuck = None
        if m.tracker.spec.cradle_bridge.max_spin_stall_steps is not None:
            spin_stuck = m.tracker.update_spin_stall(current.pen_omega_ema_palm, suppressed=m.vanish.suppress_drop)
        _, truncated, conditions = m.task.terminations(
            current,
            env.episode_length_buf,
            env.max_episode_length,
            m.vanish.suppress_drop,
            bridge_stuck=m.tracker.bridge_stuck,
            spin_stuck=spin_stuck,
        )
        conditions["time_out"] = truncated
        rewards = m.task.reward_terms(current, dist, m.vanish.vanished, failed=penalized_failures(conditions))
        cross = torch.linalg.cross(m.previous_axis, axis)
        travel = torch.atan2(cross.norm(dim=-1), (m.previous_axis * axis).sum(-1))
        ratio = (current.joint_vel.abs() / m.task.velocity_limit).amax(1)
        frame = m.task.actor_frame(current, m.bias, noisy=m.cfg.obs_noise)
        cur = m.task.actor_current(current, m.bias, coupling_mode="linear", noisy=m.cfg.obs_noise)
        m.outcome = Outcome(current, rewards, conditions, frame, cur, _finite(travel), _finite(ratio))
    return m.outcome


def reward(env, name: str):
    # RewardManager applies the per-second weight and control interval.
    return _finite(_outcome(env).rewards[name])


def termination(env, name: str):
    return _outcome(env).conditions[name]
