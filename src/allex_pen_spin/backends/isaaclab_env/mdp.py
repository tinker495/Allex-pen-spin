"""Stateless Torch terms for Isaac Lab Mimic. Everything except drop height is in the palm frame."""

import torch
from isaaclab.utils.math import quat_apply

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.task_spec import (
    ACTOR_OBSERVATIONS,
    CRITIC_OBSERVATIONS,
    PenSpinState,
)

FINGER_LINKS = tuple(
    f"R_{finger}_{part}_Link"
    for finger in hand.FINGERS
    for part in ("Yaw" if finger == "Thumb" else "Roll", "Proximal", "Middle", "Distal")
)
# Union of all 20 finger links (self-collision) and R_Palm_Link (16-link c_full pen contact map).
CONTACT_LINKS = (hand.PALM_LINK_NAME, *FINGER_LINKS)


def pen_pose(motion):
    pose = motion.pen.data.root_link_pose_w.torch
    axis = quat_apply(pose[:, 3:], motion.x_axis.expand_as(pose[:, :3]))
    return (pose[:, :3] - motion.palm) @ motion.rotation, axis @ motion.rotation


def fingertips(motion):
    positions = motion.hand.data.body_link_pose_w.torch[:, motion.tips, :3]
    return (positions - motion.palm[:, None]) @ motion.rotation


def contact_forces(env):
    """Separate self and pen loads on the 20 finger links. PhysX requires one sensing body per filter."""
    readings = [env.scene[name].data for name in FINGER_LINKS]
    total = torch.cat([s.net_forces_w.torch for s in readings], 1)
    pen = torch.cat([s.force_matrix_w.torch for s in readings], 1).sum(2)
    return total - pen, pen


def hand_link_contact_forces(env):
    """Pen contact force magnitudes ``(N, 16)`` in canonical :data:`hand.HAND_CONTACT_LINK_NAMES` order."""
    readings = [env.scene[name].data.force_matrix_w.torch for name in hand.HAND_CONTACT_LINK_NAMES]
    return torch.cat(readings, 1).sum(2).norm(dim=-1)


def _state(env, m, *, contacts=False):
    data = m.hand.data
    action = env.action_manager.get_term("fingers")
    q, v = data.joint_pos.torch[:, m.active], data.joint_vel.torch[:, m.active]
    drive = data.joint_pos_target.torch[:, m.active]
    target = action.target
    pos, axis = pen_pose(m)
    vel = m.pen.data.root_com_vel_w.torch
    # Implicit drives report an estimate at the beginning of a substep. As in
    # mjlab, evaluate the effort-limited PD law at the observed state instead.
    if m.dr_spec.enabled:
        torque = (m.kp * (drive - q) - m.kv * v).clamp(-m.task.effort_limit, m.task.effort_limit)
    else:
        torque = m.task.drive_torque(drive, q, v)
    touched = (contact_forces(env)[0].norm(dim=-1) > 1e-5).sum(-1) if contacts else torch.zeros_like(m.clip_ids)
    link_forces = hand_link_contact_forces(env)
    return PenSpinState(
        joint_pos=q,
        joint_vel=v,
        passive_joint_pos=data.joint_pos.torch[:, m.passive],
        fingertip_pos_palm=fingertips(m),
        pen_pos_palm=pos,
        pen_axis_palm=axis,
        pen_lin_vel_palm=vel[:, :3] @ m.rotation,
        pen_ang_vel_palm=vel[:, 3:] @ m.rotation,
        actuator_torque=torque,
        action=action.action,
        prev_action=action.prev_action,
        prev_prev_action=action.prev_prev_action,
        self_collisions=touched,
        joint_target=target,
        fingertip_contact_force=link_forces[:, m.distal_contact_idx],
        disturbance_wrench_palm=m.disturbance_wrench,
        hand_link_contact_force=link_forces,
    )


def _assemble(terms, layout):
    parts = []
    for t in layout:
        value = terms[t.name]
        if t.clip is not None:
            lo, hi = t.clip
            value = torch.nan_to_num(value, nan=0.0, posinf=hi, neginf=lo).clamp(lo, hi)
        else:
            value = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        parts.append(value * t.scale)
    return torch.cat(parts, 1)


def observations(env, critic: bool, noisy: bool):
    m = env.command_manager.get_term("motion")
    # A terminal read from the adapter precedes command advancement.
    # Use the successor there, without advancing the clock or any history.
    ref = m.library.reference(m.clip_ids, m.time_step + m.pending)
    dr_on = m.dr_spec.enabled
    terms = m.task.observation_terms(
        _state(env, m),
        ref,
        dr_encoded=m.dr_encoded,
        encoder_bias=None if (critic or not dr_on) else m.bias,
        pen_radius=m.radius if dr_on else None,
        pen_half_length=m.half_length if dr_on else None,
    )
    layout = CRITIC_OBSERVATIONS if critic else ACTOR_OBSERVATIONS
    values = _assemble(terms, layout)
    if noisy and not critic:
        values.add_(torch.empty_like(values).uniform_(-1, 1) * m.noise)
    return torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _outcome(env):
    # Isaac invokes separate terms before advancing the command. Evaluate
    # contacts and the common state once, then discard these values on reset
    # or clock advancement. Observations never consult this cache.
    m = env.command_manager.get_term("motion")
    if m.outcome is None:
        steps = m.time_step + 1
        ref = m.library.reference(m.clip_ids, steps)
        state = _state(env, m, contacts=True)
        completed = m.library.completed(m.clip_ids, steps)
        failed, _, conditions = m.task.terminations(
            state, ref, completed, env.episode_length_buf, env.max_episode_length
        )
        for key in ("time_out", "clip_completed"):
            conditions[key] = conditions[key] & ~failed
        m.outcome = m.task.reward_terms(state, ref), conditions
    return m.outcome


def reward(env, name: str):
    # RewardManager applies both the weight and dt.
    rewards, _ = _outcome(env)
    return torch.nan_to_num(rewards[name], nan=0.0, posinf=0.0, neginf=0.0)


def termination(env, name: str):
    _, conditions = _outcome(env)
    return conditions[name]
