"""Torch port of ``core.blind_spec`` and ``core.dr_spec`` for batches on one device.

It imports no simulator. Names, formulas and the order of events follow the NumPy reference, and
``tests/test_stage2_gym_mjlab.py`` compares both. Random numbers come from the global Torch generator, so they agree
with the reference in distribution only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from torch import Tensor

from ...core import allex_hand as hand
from ...core import blind_spec as blind
from ...core import dr_spec
from ...core.pen import solid_cylinder_inertia
from ...core.rotations import matrix_to_quat
from ...core.task_spec import CONTACT_FORCE_THRESHOLD_N, POSITION_BOUND_M
from .torch_task import gaussian_score

norm = torch.linalg.vector_norm


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def uniform(low: float, high: float, shape: tuple[int, ...], device: torch.device) -> Tensor:
    return low + (high - low) * torch.rand(shape, device=device)


def random_directions(count: int, device: torch.device) -> Tensor:
    return torch.nn.functional.normalize(torch.randn((count, 3), device=device), dim=1)


def _bound(x: Tensor, lo: float, hi: float) -> Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=hi, neginf=lo).clamp(lo, hi)


@dataclass(frozen=True)
class TorchBlindState:
    """Fields of :class:`BlindPenSpinState` as tensors. The original converts its command to NumPy."""

    joint_pos: Tensor
    joint_vel: Tensor
    joint_target: Tensor
    passive_joint_pos: Tensor
    fingertip_pos_palm: Tensor
    fingertip_contact_force: Tensor
    pen_pos_palm: Tensor
    pen_quat_palm: Tensor
    pen_axis_palm: Tensor
    pen_lin_vel_palm: Tensor
    pen_ang_vel_palm: Tensor
    actuator_torque: Tensor
    action: Tensor
    prev_action: Tensor
    prev_prev_action: Tensor
    self_collisions: Tensor
    omega_cmd_palm: Tensor
    pen_omega_ema_palm: Tensor | None = None
    disturbance_wrench_palm: Tensor | None = None
    is_vanished: Tensor | None = None
    hand_link_contact_force: Tensor | None = None

    @cached_property
    def sensor_noise(self) -> tuple[Tensor, Tensor, Tensor]:
        """One independent position, velocity and torque residual per joint in this step.

        Isaac Lab requests the history frame and FK separately on the same state snapshot.
        Keep their sample local to that snapshot, including during partial resets.
        """
        pos, _, vel, torque = blind.BLIND_ACTOR_STEP_TERMS
        dq, dv, dtau = uniform(-1, 1, (3, *self.joint_pos.shape), self.joint_pos.device).unbind(0)
        return dq * pos.noise, dv * vel.noise, dtau * torque.noise

    def encoder_readings(self, encoder_bias: Tensor, *, noisy: bool) -> tuple[Tensor, Tensor]:
        q = self.joint_pos + encoder_bias
        if not noisy:
            return q, self.joint_vel
        dq, dv, _ = self.sensor_noise
        return q + dq, self.joint_vel + dv


class TorchReactiveTask:
    """The task functions of ``core.blind_spec`` with their constants on one device."""

    def __init__(self, spec: blind.BlindPenSpinTaskSpec, device: str | torch.device):
        def constant(values) -> Tensor:
            return torch.tensor(np.asarray(values), dtype=torch.float32, device=device)

        self.spec = spec
        self.lower, self.upper = constant(hand.JOINT_LOWER), constant(hand.JOINT_UPPER)
        self.middle, self.half_range = constant(blind.JOINT_ROM_MID), constant(blind.JOINT_ROM_HALF_RANGE)
        self.default_joint_pos, self.effort_limit = constant(hand.DEFAULT_JOINT_POS), constant(hand.EFFORT_LIMIT)
        self.velocity_limit = constant(hand.VELOCITY_LIMIT)
        self.ready_pen_pos, self.palm_normal = constant(hand.READY_PEN_POS_PALM), constant(hand.PALM_NORMAL)
        self.up_palm = constant(hand.palm_rotation_w()[2])
        self.gravity_palm = constant(hand.gravity_dir_palm())
        self.distal_contact_idx = torch.tensor(hand.DISTAL_CONTACT_INDICES, dtype=torch.long, device=device)
        step_terms = blind.BLIND_ACTOR_STEP_TERMS
        self.frame_scale = constant(np.concatenate([np.full(term.dim, term.scale) for term in step_terms]))
        self.max_step_reward = spec.reward.max_step_reward(spec.timing.control_dt)

    # Action.
    def joint_target(self, action: Tensor, filtered: Tensor) -> Tensor:
        """Next joint target, which is also the state of the filter."""
        alpha = self.spec.action.ema_alpha
        target = (1 - alpha) * filtered + alpha * (self.middle + action.clamp(-1, 1) * self.half_range)
        return torch.clamp(target, self.lower, self.upper)

    # Observations.
    def actor_observations(
        self, state: TorchBlindState, encoder_bias: Tensor, *, coupling_mode: hand.CouplingMode, noisy: bool
    ) -> tuple[Tensor, Tensor]:
        """Record the history frame and current FK from one encoder sample."""
        encoders = state.encoder_readings(encoder_bias, noisy=noisy)
        return (
            self._actor_frame(state, *encoders, noisy=noisy),
            self._actor_current(state, *encoders, coupling_mode=coupling_mode),
        )

    def actor_frame(self, state: TorchBlindState, encoder_bias: Tensor, *, noisy: bool) -> Tensor:
        return self._actor_frame(state, *state.encoder_readings(encoder_bias, noisy=noisy), noisy=noisy)

    def _actor_frame(self, state: TorchBlindState, measured: Tensor, velocity: Tensor, *, noisy: bool) -> Tensor:
        """One scaled Feel-to-Grasp proprioception frame ``(N, 60)``, finite and bounded even if diverged."""
        q_rel = measured - self.default_joint_pos
        tracking = _bound(state.joint_target - measured, -2.0, 2.0)
        joint_vel = _bound(velocity, -30.0, 30.0)
        torque = _bound(state.actuator_torque / self.effort_limit, -5.0, 5.0)
        if noisy:
            torque = torque + state.sensor_noise[2]
        frame = torch.cat((q_rel, tracking, joint_vel, torque), dim=1)
        return torch.nan_to_num(frame * self.frame_scale, nan=0.0, posinf=0.0, neginf=0.0)

    def actor_current(
        self,
        state: TorchBlindState,
        encoder_bias: Tensor,
        *,
        coupling_mode: hand.CouplingMode = "quartic",
        noisy: bool,
    ) -> Tensor:
        return self._actor_current(state, *state.encoder_readings(encoder_bias, noisy=noisy), coupling_mode=coupling_mode)

    def _actor_current(
        self, state: TorchBlindState, q_meas: Tensor, q_dot_meas: Tensor, *, coupling_mode: hand.CouplingMode
    ) -> Tensor:
        """Current-step 81D blind extras ``(N, 81)`` with analytical FK strictly from noisy/biased ``(q_meas, qdot_meas)``."""
        count = state.joint_pos.shape[0]
        fk_tips, fk_tip_vel = hand.fingertip_fk_and_vel_palm_torch(q_meas, q_dot_meas, mode=coupling_mode)
        fk_passive = hand.eval_coupled_joints_torch(q_meas, mode=coupling_mode)
        fk_pair_dist = hand.fingertip_pairwise_distances_torch(fk_tips)
        action_delta = state.action - state.prev_action
        gravity = self.gravity_palm.expand(count, 3)
        current = torch.cat(
            (
                state.action,
                action_delta,
                fk_tips.flatten(1),
                _bound(fk_tip_vel.flatten(1), -5.0, 5.0) * 0.5,
                fk_passive,
                _bound(fk_pair_dist, 0.0, 0.25) * 5.0,
                gravity,
                state.omega_cmd_palm * blind.OMEGA_CMD_OBS_SCALE,
            ),
            dim=1,
        )
        return torch.nan_to_num(current, nan=0.0, posinf=0.0, neginf=0.0)

    def _resolve_link_force(self, state: TorchBlindState) -> Tensor:
        if state.hand_link_contact_force is not None:
            return state.hand_link_contact_force
        out = torch.zeros(
            (state.joint_pos.shape[0], hand.NUM_HAND_CONTACT_LINKS),
            dtype=state.fingertip_contact_force.dtype,
            device=state.fingertip_contact_force.device,
        )
        out[:, self.distal_contact_idx] = state.fingertip_contact_force
        return out

    def aux_targets(self, state: TorchBlindState, *, is_vanished: Tensor | None = None) -> Tensor:
        """Return ``(N, 23)`` float32 auxiliary distillation targets matching ``core.blind_spec.compute_blind_aux_targets``."""
        count, device = state.joint_pos.shape[0], state.joint_pos.device
        if is_vanished is not None:
            vanished = is_vanished.bool()
        elif state.is_vanished is not None:
            vanished = state.is_vanished.bool()
        else:
            vanished = torch.zeros(count, dtype=torch.bool, device=device)

        pen_pos_raw = torch.nan_to_num(state.pen_pos_palm, nan=0.0, posinf=1.0, neginf=-1.0)
        pen_pos_bounded = POSITION_BOUND_M * torch.tanh(pen_pos_raw / POSITION_BOUND_M)

        axis_raw = torch.nan_to_num(state.pen_axis_palm, nan=0.0, posinf=0.0, neginf=0.0)
        axis_norm = norm(axis_raw, dim=-1, keepdim=True)
        pen_axis = torch.where(axis_norm > 1e-8, axis_raw / axis_norm.clamp(min=1e-8), 0.0)

        link_force = self._resolve_link_force(state)
        link_contact_binary = ((link_force > CONTACT_FORCE_THRESHOLD_N) & ~vanished[:, None]).to(torch.float32)
        in_hand = self.pen_in_hand_score(state, vanished).unsqueeze(-1)
        return torch.cat((pen_pos_bounded, pen_axis, link_contact_binary, in_hand), dim=-1).to(torch.float32)

    def fingertip_distance(self, state: TorchBlindState, radius: Tensor, half_length: Tensor) -> Tensor:
        offset, shaft = state.fingertip_pos_palm - state.pen_pos_palm[:, None], state.pen_axis_palm[:, None]
        reach = half_length[:, None, None]
        along = torch.clamp((offset * shaft).sum(-1, keepdim=True), -reach, reach)
        return norm(offset - along * shaft, dim=-1) - radius[:, None]

    def pen_in_hand_score(
        self,
        state: TorchBlindState,
        vanished: Tensor | None = None,
        *,
        retention_sigma_m: float = 0.055,
        target_contact_fingers: float = 2.0,
    ) -> Tensor:
        pen_offset = norm(state.pen_pos_palm - self.ready_pen_pos, dim=-1)
        retention = gaussian_score(pen_offset, retention_sigma_m)
        in_contact = state.fingertip_contact_force > CONTACT_FORCE_THRESHOLD_N
        contact_score = (in_contact.sum(dim=-1).to(torch.float32) / target_contact_fingers).clamp(max=1.0)
        if vanished is None:
            vanished = state.is_vanished
        if vanished is not None:
            score = retention * contact_score * (~vanished.bool()).to(torch.float32)
        else:
            score = retention * contact_score
        return torch.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)

    def critic_terms(
        self,
        state: TorchBlindState,
        tip_distance: Tensor,
        dr_encoded: Tensor,
        *,
        is_vanished: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """All 25 privileged terms without scale (294D total), matching ``BLIND_CRITIC_OBSERVATIONS``.

        Velocity, geometry, and contact terms are sanitized and clamped to the exact bounds in
        ``BLIND_CRITIC_OBSERVATIONS`` so rare solver impulse spikes never blow up UnitBatchNorm.
        """
        count, device = state.joint_pos.shape[0], state.joint_pos.device
        if is_vanished is not None:
            vanished = is_vanished.bool()
        elif state.is_vanished is not None:
            vanished = state.is_vanished.bool()
        else:
            vanished = torch.zeros(count, dtype=torch.bool, device=device)

        present = (~vanished)[:, None].to(torch.float32)
        pen_pos_bounded = POSITION_BOUND_M * torch.tanh(state.pen_pos_palm / POSITION_BOUND_M)
        pen_to_tips = (state.fingertip_pos_palm - state.pen_pos_palm[:, None, :]).flatten(1)
        link_force = self._resolve_link_force(state)
        link_contact_binary = ((link_force > CONTACT_FORCE_THRESHOLD_N) & ~vanished[:, None]).to(torch.float32)
        link_contact_force = _bound(link_force, 0.0, 25.0) * present
        gravity_palm = self.gravity_palm.expand(count, 3)
        raw_omega = omega_vector(state)
        in_hand = self.pen_in_hand_score(state, vanished).unsqueeze(-1)
        wrench = (
            torch.zeros((count, 6), dtype=torch.float32, device=device)
            if state.disturbance_wrench_palm is None
            else state.disturbance_wrench_palm
        )

        return {
            "joint_pos_rel": state.joint_pos - self.default_joint_pos,
            "joint_vel": _bound(state.joint_vel, -30.0, 30.0),
            "joint_tracking_err": _bound(state.joint_target - state.joint_pos, -2.0, 2.0),
            "motor_torque_norm": _bound(state.actuator_torque / self.effort_limit, -5.0, 5.0),
            "last_action": state.action,
            "prev_action": state.prev_action,
            "gravity_palm": gravity_palm,
            "passive_joint_pos": state.passive_joint_pos,
            "fingertip_pos_palm": state.fingertip_pos_palm.flatten(1),
            "pen_to_fingertip_vectors": _bound(pen_to_tips, -0.25, 0.25),
            "fingertip_pen_dist": _bound(tip_distance, -0.05, 0.30),
            "hand_link_contact_binary": link_contact_binary,
            "hand_link_contact_force": link_contact_force,
            "pen_pos_palm": _bound(pen_pos_bounded, -0.5, 0.5),
            "pen_quat_palm": state.pen_quat_palm,
            "pen_axis_palm": state.pen_axis_palm,
            "pen_lin_vel_palm": _bound(state.pen_lin_vel_palm, -5.0, 5.0),
            "pen_ang_vel_palm": _bound(state.pen_ang_vel_palm, -50.0, 50.0),
            "omega_cmd_palm": state.omega_cmd_palm,
            "pen_omega_perp_palm": _bound(raw_omega, -50.0, 50.0),
            "omega_err_palm": _bound(raw_omega - state.omega_cmd_palm, -50.0, 50.0),
            "pen_in_hand_score": in_hand,
            "dr_params": dr_encoded,
            "disturbance_wrench_palm": _bound(wrench, -5.0, 5.0),
            "is_vanished": vanished.to(torch.float32).unsqueeze(-1),
        }

    # Rewards, metrics and terminations.
    def command_axis(self, command: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``(speed, axis, is_spinning)``. A command to hold has the palm normal as its axis."""
        speed = norm(command, dim=1)
        spinning = speed > self.spec.reward.cmd_speed_eps_rad_s
        axis = command / torch.where(spinning, speed, 1.0)[:, None]
        return speed, torch.where(spinning[:, None], axis, self.palm_normal), spinning

    def spin_metrics(self, state: TorchBlindState) -> dict[str, Tensor]:
        omega = omega_vector(state)
        raw_err = norm(omega - state.omega_cmd_palm, dim=1)
        raw_rate = (omega * self.command_axis(state.omega_cmd_palm)[1]).sum(1)
        # Guard logged episode averages against single-step contact explosions (|omega| > max_speed or non-finite).
        if state.pen_omega_ema_palm is not None:
            valid = torch.isfinite(omega).all(dim=1)
        else:
            valid = torch.isfinite(state.pen_ang_vel_palm).all(dim=1) & (
                state.pen_ang_vel_palm.abs().amax(dim=1) <= self.spec.termination.max_speed
            )
        return {
            "omega_err_rad_s": torch.where(valid, raw_err, 0.0),
            "spin_rate_along_cmd": torch.where(valid, raw_rate, 0.0),
        }

    def spin_rates_by_direction(self, command: Tensor, rate: Tensor) -> dict[str, Tensor]:
        """Mean of ``rate`` over the rows commanded to spin about +x (CCW) and -x (CW), 0 when there are none.

        One scalar per direction for the whole batch, so that a policy that only follows one of them shows.
        ``rate`` is ``spin_metrics()["spin_rate_along_cmd"]``. Stays on the device.
        """
        x, eps = command[:, 0], self.spec.reward.cmd_speed_eps_rad_s
        return {
            name: torch.where(rows, rate, 0.0).sum() / rows.sum().clamp(min=1)
            for name, rows in (("spin_rate_ccw", x > eps), ("spin_rate_cw", x < -eps))
        }

    def reward_terms(
        self, state: TorchBlindState, tip_distance: Tensor, vanished: Tensor | None = None, *, failed: Tensor | None = None
    ) -> dict[str, Tensor]:
        """``failed`` marks the rows whose episode this step ends in failure (``blind_spec.penalized_failures``)."""
        spec = self.spec.reward
        cmd_speed, axis, spinning = self.command_axis(state.omega_cmd_palm)
        axis_unit = torch.nn.functional.normalize(state.pen_axis_palm, dim=1)
        omega_vec = omega_vector(state)
        plane_sin = (axis_unit * axis).sum(1).abs()
        plane_excess = (plane_sin - spec.plane_align_deadband).clamp(min=0.0)
        spin_plane_align = gaussian_score(plane_excess, spec.plane_align_sigma)
        plane_gate = torch.where(spinning, spin_plane_align, 1.0)
        load = state.actuator_torque.abs() / self.effort_limit
        excess = (load - spec.torque_excess_threshold).clamp(min=0) / (1 - spec.torque_excess_threshold)
        fingers = (state.fingertip_contact_force > spec.contact_force_threshold).sum(1)
        pen_offset = norm(state.pen_pos_palm - self.ready_pen_pos, dim=1)
        retention = gaussian_score(pen_offset, spec.pen_retention_sigma_m)
        bridge = self.spec.command.cradle_bridge
        drift = (pen_offset - bridge.max_pos_offset_m).clamp(min=0.0) / bridge.max_pos_offset_m
        spin_gate = retention * gaussian_score(norm(state.pen_lin_vel_palm, dim=1), spec.spin_lin_vel_sigma_m_s) * plane_gate
        omega_err_norm = norm(omega_vec - state.omega_cmd_palm, dim=1)
        safe_cmd_speed = cmd_speed.clamp(min=spec.cmd_speed_eps_rad_s)
        spin_along = (omega_vec * axis).sum(1)
        min_active_speed = (blind.STALL_SPEED_FRACTION * cmd_speed).clamp(min=blind.STALL_MIN_SPEED_RAD_S)
        stall_frac = (1.0 - spin_along.clamp(min=0.0) / min_active_speed).clamp(0.0, 1.0)
        e_err = torch.exp(-omega_err_norm / spec.spin_laplacian_sigma_rad_s)
        e_zero = torch.exp(-safe_cmd_speed / spec.spin_laplacian_sigma_rad_s)
        lap_score = ((e_err - e_zero) / (1.0 - e_zero).clamp(min=1e-6)).clamp(-0.5, 1.0)
        vel_sigma = torch.where(spinning, spec.spin_vel_sigma_rad_s, spec.spin_hold_sigma_rad_s)
        vel_scale = torch.where(spinning, 1.0, spec.spin_hold_scale)
        terms = {
            "spin_vel_tracking": spin_gate * vel_scale * torch.exp(-torch.square(omega_err_norm / vel_sigma)),
            "spin_axis_progress": torch.where(spinning, torch.where(lap_score > 0.0, spin_gate * lap_score, lap_score), 0.0),
            "pen_retention": retention,
            "spin_plane_align": spin_plane_align,
            "fingertip_proximity": gaussian_score(tip_distance.clamp(min=0), spec.fingertip_prox_sigma_m).mean(1),
            "fingertip_contact": (fingers / spec.target_contact_fingers).clamp(max=1.0),
            "action_rate": torch.square(state.action - state.prev_action).sum(1),
            "action_accel": torch.square(state.action - 2 * state.prev_action + state.prev_prev_action).sum(1),
            "torque": torch.square(load).sum(1),
            "torque_excess": torch.square(excess).sum(1),
            "mech_power": (state.actuator_torque * state.joint_vel).abs().sum(1),
            "self_collision": state.self_collisions.float(),
            "pen_drift": bridge.drift_penalty_weight * torch.square(drift).clamp(max=blind.PEN_DRIFT_CLIP),
            "pen_stall": torch.where(spinning, bridge.spin_stall_penalty_weight * stall_frac, 0.0),
            "failure": torch.zeros_like(retention)
            if failed is None
            else failed.to(retention.dtype) * (bridge.failure_penalty / self.spec.timing.control_dt),
        }
        if vanished is not None:
            terms |= {name: terms[name] * ~vanished for name in spec.PEN_DEPENDENT_TERMS}
        return terms

    def step_reward(self, terms: dict[str, Tensor]) -> Tensor:
        """Weighted sum of ``reward_terms`` for one control step. Terms that are not finite count as zero."""
        dt, weights = self.spec.timing.control_dt, self.spec.reward.weights()
        weighted = [dt * weights[name] * torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0) for name, value in terms.items()]
        return torch.stack(weighted).sum(dim=0)

    def terminations(
        self, state: TorchBlindState, episode_steps: Tensor, max_episode_steps: int, suppressed: Tensor | None = None,
        *, bridge_stuck: Tensor | None = None, spin_stuck: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """``(terminated, truncated, conditions)``. The step limit is an argument, because JAXBL can override it."""
        limits = self.spec.termination
        fast = torch.cat((state.pen_lin_vel_palm, state.joint_vel), dim=1)
        pose = (state.joint_pos, state.pen_pos_palm, state.pen_quat_palm, state.pen_axis_palm, state.pen_ang_vel_palm)
        finite = torch.isfinite(torch.cat((fast, *pose), dim=1)).all(dim=1)
        conditions = {
            "unstable": ~finite | (fast.abs() > limits.max_speed).any(dim=1),
            "dropped": state.pen_pos_palm @ self.up_palm < -limits.drop_below_palm_m,
            "far_from_palm": norm(state.pen_pos_palm - self.ready_pen_pos, dim=1) > limits.max_palm_distance_m,
        }
        if bridge_stuck is not None:
            conditions["bridge_stuck"] = bridge_stuck.clone()
        if spin_stuck is not None:
            conditions["spin_stuck"] = spin_stuck.clone()
        if suppressed is not None:
            names = [name for name in blind.PENALIZED_FAILURES if name in conditions]
            conditions |= {name: conditions[name] & ~suppressed for name in names}
        terminated = torch.stack(tuple(conditions.values())).any(dim=0)
        conditions["time_out"] = episode_steps >= max_episode_steps
        return terminated, conditions["time_out"] & ~terminated, conditions


def compute_blind_aux_targets_torch(
    state: TorchBlindState,
    *,
    is_vanished: Tensor | None = None,
    retention_sigma_m: float = 0.055,
    target_contact_fingers: float = 2.0,
) -> Tensor:
    """Standalone Torch port of ``core.blind_spec.compute_blind_aux_targets`` returning ``(N, 23)`` float32.

    Layout: ``[pen_pos_bounded(3), pen_axis_palm(3), hand_link_contact_binary(16), pen_in_hand_score(1)]``.
    """
    count, device = state.joint_pos.shape[0], state.joint_pos.device
    if is_vanished is not None:
        vanished = is_vanished.bool()
    elif state.is_vanished is not None:
        vanished = state.is_vanished.bool()
    else:
        vanished = torch.zeros(count, dtype=torch.bool, device=device)

    pen_pos_raw = torch.nan_to_num(state.pen_pos_palm, nan=0.0, posinf=1.0, neginf=-1.0)
    pen_pos_bounded = POSITION_BOUND_M * torch.tanh(pen_pos_raw / POSITION_BOUND_M)

    axis_raw = torch.nan_to_num(state.pen_axis_palm, nan=0.0, posinf=0.0, neginf=0.0)
    axis_norm = norm(axis_raw, dim=-1, keepdim=True)
    pen_axis = torch.where(axis_norm > 1e-8, axis_raw / axis_norm.clamp(min=1e-8), 0.0)

    if state.hand_link_contact_force is not None:
        link_force = state.hand_link_contact_force
    else:
        distal_idx = torch.tensor(hand.DISTAL_CONTACT_INDICES, dtype=torch.long, device=device)
        link_force = torch.zeros(
            (count, hand.NUM_HAND_CONTACT_LINKS),
            dtype=state.fingertip_contact_force.dtype,
            device=device,
        )
        link_force[:, distal_idx] = state.fingertip_contact_force
    link_contact_binary = ((link_force > CONTACT_FORCE_THRESHOLD_N) & ~vanished[:, None]).to(torch.float32)

    ready_pos = torch.tensor(hand.READY_PEN_POS_PALM, dtype=torch.float32, device=device)
    pen_offset = norm(state.pen_pos_palm - ready_pos, dim=-1)
    retention = gaussian_score(pen_offset, retention_sigma_m)
    in_contact = state.fingertip_contact_force > CONTACT_FORCE_THRESHOLD_N
    contact_score = (in_contact.sum(dim=-1).to(torch.float32) / target_contact_fingers).clamp(max=1.0)
    in_hand = torch.nan_to_num(retention * contact_score * (~vanished).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
    return torch.cat((pen_pos_bounded, pen_axis, link_contact_binary, in_hand.unsqueeze(-1)), dim=-1).to(torch.float32)


def axis_rotation_vector(prev_axis: Tensor, cur_axis: Tensor, dt: float) -> Tensor:
    """Differentiated 3D pen-axis rotation vector ``(angle / dt) * (a_prev x a_cur) / ||a_prev x a_cur||``."""
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    out_dtype = prev_axis.dtype
    prev = prev_axis.to(torch.float64)
    cur = cur_axis.to(torch.float64)
    prev_norm = norm(prev, dim=-1, keepdim=True)
    cur_norm = norm(cur, dim=-1, keepdim=True)
    a_prev = torch.where(prev_norm > 1e-8, prev / prev_norm.clamp(min=1e-8), 0.0)
    a_cur = torch.where(cur_norm > 1e-8, cur / cur_norm.clamp(min=1e-8), 0.0)
    cross = torch.linalg.cross(a_prev, a_cur, dim=-1)
    cross_norm = norm(cross, dim=-1, keepdim=True)
    dot = (a_prev * a_cur).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.atan2(cross_norm, dot)
    unit_axis = torch.where(cross_norm >= 1e-8, cross / cross_norm.clamp(min=1e-8), 0.0)
    return ((angle / dt) * unit_axis).to(out_dtype)


def transverse_velocity(state: TorchBlindState) -> Tensor:
    axis = torch.nn.functional.normalize(state.pen_axis_palm, dim=1)
    return state.pen_ang_vel_palm - (state.pen_ang_vel_palm * axis).sum(1, keepdim=True) * axis


def omega_vector(state: TorchBlindState) -> Tensor:
    """Return EMA differentiated axis rotation vector when present, else instantaneous transverse omega."""
    if state.pen_omega_ema_palm is not None:
        return state.pen_omega_ema_palm
    return transverse_velocity(state)


def is_blind_hold_stable_torch(
    joint_vel: Tensor,
    motor_torque_norm: Tensor,
    spec: blind.CradleBridgeSpec,
    *,
    joint_pos_rel: Tensor | None = None,
    joint_tracking_err: Tensor | None = None,
) -> Tensor:
    """Device mirror of :func:`core.blind_spec.is_blind_hold_stable` in float64 for exact parity."""
    if joint_vel.ndim != 2 or joint_vel.shape[1] != hand.NUM_ACTIVE:
        raise ValueError(f"joint_vel has shape {tuple(joint_vel.shape)}, expected (N, {hand.NUM_ACTIVE})")
    if motor_torque_norm.shape != joint_vel.shape:
        raise ValueError(
            f"motor_torque_norm has shape {tuple(motor_torque_norm.shape)}, expected {tuple(joint_vel.shape)}"
        )
    q_vel = joint_vel.to(torch.float64)
    tau_norm = motor_torque_norm.to(torch.float64)
    finite = torch.isfinite(q_vel).all(dim=1) & torch.isfinite(tau_norm).all(dim=1)
    for name, extra in (("joint_pos_rel", joint_pos_rel), ("joint_tracking_err", joint_tracking_err)):
        if extra is not None:
            if extra.shape != joint_vel.shape:
                raise ValueError(f"{name} has shape {tuple(extra.shape)}, expected {tuple(joint_vel.shape)}")
            finite = finite & torch.isfinite(extra).all(dim=1)
    vel_l2 = norm(q_vel, dim=1)
    tau_l2 = norm(tau_norm, dim=1)
    finite = finite & torch.isfinite(vel_l2) & torch.isfinite(tau_l2)
    quiescent = vel_l2 <= spec.max_joint_vel_l2
    supported = (tau_l2 >= spec.min_hold_torque_l2) | (vel_l2 <= spec.static_joint_vel_l2)
    return finite & quiescent & supported


def is_blind_hold_stable_from_frame_torch(frame: Tensor, spec: blind.CradleBridgeSpec) -> Tensor:
    """Device mirror of :func:`core.blind_spec.is_blind_hold_stable_from_frame` over ``(N, 60)`` frames."""
    if frame.ndim != 2 or frame.shape[1] != blind.BLIND_ACTOR_STEP_DIM:
        raise ValueError(f"frame has shape {tuple(frame.shape)}, expected (N, {blind.BLIND_ACTOR_STEP_DIM})")
    f64 = frame.to(torch.float64)
    pos_sl, pos_scale = blind.BLIND_ACTOR_STEP_LAYOUT["joint_pos_rel"]
    err_sl, err_scale = blind.BLIND_ACTOR_STEP_LAYOUT["joint_tracking_err"]
    vel_sl, vel_scale = blind.BLIND_ACTOR_STEP_LAYOUT["joint_vel"]
    tau_sl, tau_scale = blind.BLIND_ACTOR_STEP_LAYOUT["motor_torque_norm"]
    return is_blind_hold_stable_torch(
        f64[:, vel_sl] / vel_scale,
        f64[:, tau_sl] / tau_scale,
        spec,
        joint_pos_rel=f64[:, pos_sl] / pos_scale,
        joint_tracking_err=f64[:, err_sl] / err_scale,
    )


def is_pen_cradled_torch(
    state: TorchBlindState,
    spec: blind.CradleBridgeSpec,
    ready_pen_pos: Tensor | None = None,
    *,
    frame: Tensor | None = None,
) -> Tensor:
    """Device equivalent of :func:`core.blind_spec.is_pen_cradled` (100% blind proprioception-only).

    ``ready_pen_pos`` is retained strictly as an unused optional parameter for backward signature compatibility and is
    never read. When ``frame`` ``(N, 60)`` is supplied, evaluates directly on the exact noisy/biased actor frame.
    """
    del ready_pen_pos
    if frame is not None:
        if frame.shape[0] != state.joint_pos.shape[0]:
            raise ValueError(f"frame has {frame.shape[0]} rows, expected {state.joint_pos.shape[0]}")
        return is_blind_hold_stable_from_frame_torch(frame, spec)
    q = state.joint_pos.to(torch.float64)
    q_target = state.joint_target.to(torch.float64)
    q_vel = state.joint_vel.to(torch.float64)
    default_q = q.new_tensor(hand.DEFAULT_JOINT_POS)
    effort_limit = q.new_tensor(hand.EFFORT_LIMIT)
    tau_norm = state.actuator_torque.to(torch.float64) / effort_limit
    return is_blind_hold_stable_torch(
        q_vel,
        tau_norm,
        spec,
        joint_pos_rel=q - default_q,
        joint_tracking_err=q_target - q,
    )


def turns_axis(current: Tensor, target: Tensor, bridge: blind.CradleBridgeSpec) -> Tensor:
    """Device equivalent of ``blind_spec._turns_axis``."""
    norms = (norm(current, dim=1) * norm(target, dim=1)).clamp(min=1e-12)
    return (current * target).sum(dim=1) <= bridge.max_direct_axis_cos * norms


# --- State machines -------------------------------------------------------------------------------
# Every tensor in ``state`` is only changed in place, so that it can be saved and restored.
class TorchSpinCommands:
    """GPU version of :class:`SpinCommandTracker`."""

    def __init__(self, num_envs: int, spec: blind.SpinCommandSpec, device: str | torch.device):
        self.spec, self.device = spec, torch.device(device)
        self.omega = torch.zeros((num_envs, 3), device=device)
        self.countdown = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.resampled_this_step = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.bridging = torch.zeros_like(self.resampled_this_step)
        self.pending_omega = torch.zeros_like(self.omega)
        self.cradle_streak = torch.zeros(num_envs, dtype=torch.int32, device=device)
        self.bridge_steps = torch.zeros_like(self.cradle_streak)
        self.bridges_completed = torch.zeros_like(self.cradle_streak)
        self.spin_stall_steps = torch.zeros_like(self.cradle_streak)
        self.stall_cmd = torch.zeros_like(self.omega)  # The command that ``spin_stall_steps`` counts under.
        self.state = (
            self.omega, self.countdown, self.resampled_this_step, self.bridging,
            self.pending_omega, self.cradle_streak, self.bridge_steps, self.bridges_completed,
            self.spin_stall_steps, self.stall_cmd,
        )

    @property
    def bridge_stuck(self) -> Tensor:
        """Rows that have bridged for ``max_bridge_fail_steps`` without a release. False once the bridge ends."""
        limit = self.spec.cradle_bridge.max_bridge_fail_steps
        if limit is None:
            return torch.zeros_like(self.bridging)
        return self.bridging & (self.bridge_steps >= limit)

    @property
    def spin_stuck(self) -> Tensor:
        """Rows whose spin command went unfollowed for ``max_spin_stall_steps`` consecutive steps."""
        limit = self.spec.cradle_bridge.max_spin_stall_steps
        if limit is None:
            return torch.zeros_like(self.bridging)
        return self.spin_stall_steps >= limit

    def update_spin_stall(self, omega_vec: Tensor, *, suppressed: Tensor | None = None) -> Tensor:
        """Device equivalent of ``SpinCommandTracker.update_spin_stall``, with dense masks only."""
        bridge = self.spec.cradle_bridge
        if bridge.max_spin_stall_steps is None:
            return self.spin_stuck
        speed = norm(self.omega, dim=1)
        counting = (speed > blind.SPIN_CMD_EPS_RAD_S) & ~self.bridging
        if suppressed is not None:
            counting &= ~suppressed
        along = (omega_vec * self.omega).sum(1) / speed.clamp(min=blind.SPIN_CMD_EPS_RAD_S)
        threshold = (bridge.spin_stall_min_frac * speed).clamp(min=bridge.spin_stall_min_rad_s)
        changed = (self.omega != self.stall_cmd).any(dim=1)
        slow = counting & ~(along >= threshold)  # A rate that is not finite does not follow.
        self.spin_stall_steps.masked_fill_(changed, 0).add_(1).masked_fill_(~slow, 0)
        self.stall_cmd.copy_(self.omega)
        return self.spin_stuck

    def sample(self, count: int) -> Tensor:
        spec, device = self.spec, self.device
        axis = torch.zeros((count, 3), device=device)
        axis[:, 0] = 1.0
        if spec.preset == "tilted_3d":
            cosine = uniform(math.cos(math.radians(spec.max_tilt_deg)), 1.0, (count,), device)
            sine, phi = torch.sqrt((1 - cosine**2).clamp(min=0)), uniform(-math.pi, math.pi, (count,), device)
            axis = torch.stack((cosine, sine * torch.cos(phi), sine * torch.sin(phi)), dim=1)
        speed = uniform(*spec.speed_range_rad_s, (count,), device)
        speed = torch.where(torch.rand(count, device=device) < spec.hold_prob, 0.0, speed)
        if spec.allow_reverse:
            speed = torch.where(torch.rand(count, device=device) < spec.reverse_prob, -speed, speed)
        return axis * speed[:, None]

    def _intervals(self, count: int) -> Tensor:
        low, high = self.spec.resample_interval_steps or (-1, -1)
        return torch.randint(low, high + 1, (count,), device=self.device)

    def reset(self, env_ids: Tensor, fixed: tuple[float, ...] | None = None) -> None:
        count = len(env_ids)
        self.omega[env_ids] = self.sample(count) if fixed is None else self.omega.new_tensor(fixed)
        self.countdown[env_ids] = self._intervals(count)
        self.resampled_this_step[env_ids] = False
        self.bridging[env_ids] = False
        self.pending_omega[env_ids] = 0
        self.cradle_streak[env_ids] = 0
        self.bridge_steps[env_ids] = 0
        self.bridges_completed[env_ids] = 0
        self.spin_stall_steps[env_ids] = 0
        self.stall_cmd[env_ids] = 0

    def request_command(self, omega_cmd, env_ids=None, *, via_cradle: bool = True) -> Tensor:
        """Retarget without restarting a bridge. Return the validated destination for command locks."""
        rows = blind.command_rows(env_ids)
        current = self.omega[rows]
        target = torch.as_tensor(omega_cmd, device=self.device, dtype=current.dtype).detach().clone()
        if target.shape not in ((3,), current.shape) or not torch.isfinite(target).all():
            raise ValueError(f"omega_cmd must be finite with shape (3,) or {tuple(current.shape)}")
        wait = torch.zeros_like(self.bridging[rows])
        if via_cradle and self.spec.cradle_bridge.enabled:
            spinning = norm(current, dim=1) > 0.1
            goal = target.expand_as(current)
            to_hold = norm(goal, dim=1) <= 0.1
            changed = (current != goal).any(dim=1) & (to_hold | turns_axis(current, goal, self.spec.cradle_bridge))
            wait = self.bridging[rows] | (spinning & changed)
        self.bridging[rows] = wait
        self.pending_omega[rows] = torch.where(wait[:, None], target, 0.0)
        self.omega[rows] = torch.where(wait[:, None], 0.0, target)
        self.cradle_streak[rows] *= wait
        self.bridge_steps[rows] *= wait
        return target

    def step(self, active: Tensor, is_cradled: Tensor | None = None) -> None:
        """Use dense masks so the control loop never has to read device rows on the host."""
        bridge = self.spec.cradle_bridge
        self.resampled_this_step.zero_()
        if bridge.enabled:
            waiting = active & self.bridging
            active = active & ~self.bridging
            self.omega.masked_fill_(self.bridging[:, None], 0)
            self.bridge_steps.add_(waiting)
            stable = waiting & (False if is_cradled is None else is_cradled)
            self.cradle_streak.add_(1).masked_fill_(~stable, 0)
            release = waiting & (self.cradle_streak >= bridge.min_hold_steps)
            if bridge.max_bridge_steps is not None:
                release |= waiting & (self.bridge_steps >= bridge.max_bridge_steps)
            self.omega.copy_(torch.where(release[:, None], self.pending_omega, self.omega))
            self.pending_omega.masked_fill_(release[:, None], 0)
            self.bridging.logical_and_(~release)
            self.bridge_steps.masked_fill_(release, 0)
            self.cradle_streak.masked_fill_(release, 0)
            self.bridges_completed.add_(release)
            self.resampled_this_step.copy_(release)
        if self.spec.resample_interval_steps is None:
            return
        self.countdown -= active.long()
        due, count = active & (self.countdown <= 0), len(active)
        target = self.sample(count)
        if bridge.enabled:
            wait = due & (norm(self.omega, dim=1) > 0.1) & (norm(target, dim=1) > 0.1)
            wait &= turns_axis(self.omega, target, bridge)
            self.bridging.logical_or_(wait)
            self.pending_omega.copy_(torch.where(wait[:, None], target, self.pending_omega))
            target.masked_fill_(wait[:, None], 0)
        self.omega.copy_(torch.where(due[:, None], target, self.omega))
        self.resampled_this_step.logical_or_(due)
        redraw = self.resampled_this_step & ~self.bridging
        self.countdown.copy_(torch.where(redraw, self._intervals(count), self.countdown))


@dataclass(frozen=True)
class PenPlacement:
    """Rows of ``moved`` get a new pen state, in the palm frame."""

    moved: Tensor
    pos: Tensor
    quat: Tensor
    lin_vel: Tensor
    ang_vel: Tensor


class TorchVanishReappear:
    """GPU version of :class:`VanishReappearTracker`."""

    def __init__(self, num_envs: int, spec: blind.VanishReappearSpec, device: str | torch.device):
        self.spec, self.device, self.num_envs = spec, torch.device(device), num_envs
        self.vanished, self.reappeared = torch.zeros((2, num_envs), dtype=torch.bool, device=device)
        self.remaining, self.grace, self.cooldown = torch.zeros((3, num_envs), dtype=torch.long, device=device)
        self.state = (self.vanished, self.reappeared, self.remaining, self.grace, self.cooldown)
        self._park = torch.tensor(spec.vanish_park_pos_palm, device=device)
        self._center = torch.tensor(spec.reappear_pos_center_palm, device=device)
        self._jitter = torch.tensor(spec.reappear_pos_jitter_m, device=device)
        flat = matrix_to_quat(blind._FLAT_PEN_BASE_ROT)  # Shaft along the fingers.
        self._flat = torch.tensor(flat, dtype=torch.float32, device=device)

    @property
    def suppress_drop(self) -> Tensor:
        return self.vanished | (self.grace > 0) | self.reappeared

    def reset(self, env_ids: Tensor) -> None:
        for tensor in (self.vanished, self.reappeared, self.remaining, self.grace):
            tensor[env_ids] = 0
        self.cooldown[env_ids] = self.spec.min_steps_before_first

    def step(self, pen_quat_palm: Tensor, *, force_vanish: Tensor | None = None) -> PenPlacement:
        spec, before = self.spec, self.vanished.clone()
        self.grace.sub_(1).clamp_(min=0)
        self.remaining -= before.long()
        back = before & (self.remaining <= 0)
        eligible = ~before & (self.cooldown <= 0)
        self.cooldown.copy_(torch.where(before, self.cooldown, (self.cooldown - 1).clamp(min=0)))
        self.cooldown.masked_fill_(back, spec.cooldown_steps)
        self.grace.masked_fill_(back, spec.reappear_grace_steps)
        gone = eligible & (torch.rand(self.num_envs, device=self.device) < spec.prob_per_step)
        if force_vanish is not None:
            gone = ~before & force_vanish
        low, high = spec.vanish_duration_steps
        duration = torch.randint(low, high + 1, (self.num_envs,), device=self.device)
        self.remaining.copy_(torch.where(gone, duration, self.remaining.masked_fill(back, 0)))
        self.grace.masked_fill_(gone, 0)
        self.reappeared.copy_(back)
        self.vanished.copy_((before & ~back) | gone)

        pose, here = self.sample_pose(self.num_envs), self.vanished[:, None]
        return PenPlacement(
            moved=self.vanished | back,
            pos=torch.where(here, self._park, pose[0]),
            quat=torch.where(here, pen_quat_palm, pose[1]),
            lin_vel=pose[2] * ~here,
            ang_vel=pose[3] * ~here,
        )

    def sample_pose(self, count: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        spec, device = self.spec, self.device
        zero = torch.zeros(count, device=device)
        yaw = 0.5 * uniform(*spec.reappear_yaw_range_rad, (count,), device)
        tilt = 0.5 * uniform(0.0, spec.reappear_tilt_max_rad, (count,), device)
        azimuth = uniform(-math.pi, math.pi, (count,), device)
        yaw_quat = torch.stack((torch.cos(yaw), torch.sin(yaw), zero, zero), dim=1)
        tilt_quat = torch.stack((torch.cos(tilt), zero, torch.sin(tilt) * torch.cos(azimuth), torch.sin(tilt) * torch.sin(azimuth)), dim=1)
        quat = quat_mul(tilt_quat, quat_mul(yaw_quat, self._flat.expand(count, 4)))
        return (
            self._center + self._jitter * uniform(-1, 1, (count, 3), device),
            torch.where(quat[:, :1] < 0, -quat, quat),
            uniform(-spec.reappear_lin_vel_max_m_s, spec.reappear_lin_vel_max_m_s, (count, 3), device),
            uniform(-spec.reappear_ang_vel_max_rad_s, spec.reappear_ang_vel_max_rad_s, (count, 3), device),
        )


class TorchDisturbances:
    """GPU version of :class:`DisturbancePulseTracker`. ``wrench`` is force and torque in the palm frame."""

    def __init__(self, num_envs: int, spec: dr_spec.DisturbancePulseSpec, device: str | torch.device):
        self.spec = spec
        self.remaining = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.wrench = torch.zeros((num_envs, 6), device=device)
        self.state = (self.remaining, self.wrench)

    def reset(self, env_ids: Tensor) -> None:
        self.remaining[env_ids] = 0
        self.wrench[env_ids] = 0.0

    def step(self, suppressed: Tensor) -> Tensor:
        spec, count, device = self.spec, len(self.remaining), self.remaining.device
        self.remaining.sub_(1).clamp_(min=0).masked_fill_(suppressed, 0)
        start = (self.remaining == 0) & ~suppressed & (torch.rand(count, device=device) < spec.prob_per_step)
        low, high = spec.duration_steps
        self.remaining.copy_(torch.where(start, torch.randint(low, high + 1, (count,), device=device), self.remaining))
        force = random_directions(count, device) * uniform(0.0, spec.force_max_n, (count, 1), device)
        torque = random_directions(count, device) * uniform(0.0, spec.torque_max_nm, (count, 1), device)
        wrench = torch.where(start[:, None], torch.cat((force, torque), dim=1), self.wrench)
        self.wrench.copy_(wrench * (self.remaining > 0)[:, None])
        return self.wrench


# --- Domain randomization -------------------------------------------------------------------------
class TorchDRParams:
    """GPU version of :class:`EpisodeDRParams`, with one tensor per field and the encoding for the critic."""

    def __init__(self, num_envs: int, spec: dr_spec.PenSpinDRSpec, device: str | torch.device):
        self.spec, self.device = spec, torch.device(device)
        self.kp_nominal, self.kv_nominal, self.frictionloss_nominal, self.armature_nominal = (
            torch.tensor(np.array(value), dtype=torch.float32, device=device)
            for value in (hand.KP, hand.KV, hand.FRICTIONLOSS, hand.ARMATURE)
        )
        nominal = dr_spec.sample_dr_params(dr_spec.NOMINAL_DR, num_envs)
        self.values = {
            name: torch.tensor(getattr(nominal, name), dtype=torch.float32, device=device)
            for name, _ in dr_spec.DR_PRIVILEGED_LAYOUT
        }
        self.encoded = torch.zeros((num_envs, dr_spec.DR_PRIVILEGED_DIM), device=device)
        self.state = (*self.values.values(), self.encoded)
        self._encode()

    def __getitem__(self, name: str) -> Tensor:
        return self.values[name]

    def sample(self, env_ids: Tensor) -> None:
        for name, width in dr_spec.DR_PRIVILEGED_LAYOUT:
            low, high = getattr(self.spec, name)
            columns = width if self.spec.per_joint_hand_dr else 1
            value = uniform(low, high, (len(env_ids), columns), self.device)
            self.values[name][env_ids] = value.expand(-1, width) if width > 1 else value[:, 0]
        self._encode()

    def assign(self, env_ids: Tensor, params: dr_spec.EpisodeDRParams) -> None:
        """Use given parameters, for example those of another backend."""
        for name, value in self.values.items():
            value[env_ids] = torch.as_tensor(getattr(params, name), dtype=torch.float32, device=self.device)
        self._encode()

    def _encode(self) -> None:
        parts = []
        for name, width in dr_spec.DR_PRIVILEGED_LAYOUT:
            low, high = getattr(self.spec, name)
            value = self.values[name].reshape(-1, width)
            parts.append((2 * (value - low) / (high - low) - 1).clamp(-1, 1) if high > low else torch.zeros_like(value))
        self.encoded.copy_(torch.cat(parts, dim=1))

    @property
    def radius(self) -> Tensor:
        return 0.5 * self["diameter_m"]

    @property
    def half_length(self) -> Tensor:
        return 0.5 * self["length_m"]

    @property
    def inertia(self) -> Tensor:
        """Moments about the pen centre along the axes of its body frame."""
        return torch.stack(solid_cylinder_inertia(self["mass_kg"], self.radius, self["length_m"]), dim=1)

    @property
    def kp(self) -> Tensor:
        return self["kp_scale"] * self.kp_nominal

    @property
    def kv(self) -> Tensor:
        return self["kv_scale"] * self.kv_nominal

    @property
    def frictionloss(self) -> Tensor:
        return self["frictionloss_scale"] * self.frictionloss_nominal

    @property
    def armature(self) -> Tensor:
        return self["armature_scale"] * self.armature_nominal
