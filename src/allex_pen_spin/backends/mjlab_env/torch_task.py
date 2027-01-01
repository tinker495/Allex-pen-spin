"""Torch port of ``core.motion`` and ``core.task_spec`` for batches on a GPU.

It imports no simulator. The names, formulas and argument order follow the NumPy reference, and
``tests/test_gym_and_mjlab_envs.py`` compares both on random states. States and references use the same
dataclasses as the reference, with tensors as fields.
"""

from __future__ import annotations

from dataclasses import fields

import numpy as np
import torch
from torch import Tensor

from ...core import allex_hand as hand
from ...core import task_spec as task
from ...core.dr_spec import DR_PRIVILEGED_DIM
from ...core.motion import AdaptiveSamplingSpec, AdaptiveStartSampler, PenSpinMotionLibrary, ReferenceFrame
from ...core.start_states import ARRAYS, VELOCITIES, StartStates, evaluation_start


class TorchMotionLibrary:
    """All clips in one table, so that a reference lookup is a single gather."""

    VELOCITIES = ("joint_vel", "pen_lin_vel_palm", "pen_ang_vel_palm")

    def __init__(self, library: PenSpinMotionLibrary, device: str | torch.device):
        self.names, self.dt, self.num_clips = library.names, library.dt, library.num_clips
        self.starts = torch.as_tensor(library.starts, device=device)
        self.lengths = torch.as_tensor(library.lengths, device=device)
        arrays = {
            f.name: library.arrays[f.name]
            for f in fields(ReferenceFrame)
            if not f.name.startswith(("next_", "future"))
        }
        self._shapes = {name: array.shape[1:] for name, array in arrays.items()}
        self._sizes = [int(np.prod(shape)) for shape in self._shapes.values()]
        table = np.concatenate([array.reshape(len(array), -1) for array in arrays.values()], axis=1)
        self._table = torch.as_tensor(table, dtype=torch.float32, device=device)
        pen = np.concatenate((arrays["pen_pos_palm"], arrays["pen_axis_palm"]), axis=1)
        self._pen = torch.as_tensor(pen, dtype=torch.float32, device=device)

    def frame_ids(self, clip_ids: Tensor, time_steps: Tensor) -> Tensor:
        return self.starts[clip_ids] + torch.minimum(time_steps.clamp(min=0), self.lengths[clip_ids] - 1)

    def lookup(self, clip_ids: Tensor, time_steps: Tensor) -> dict[str, Tensor]:
        """Every array by name. A held first frame has no velocity."""
        parts = self._table[self.frame_ids(clip_ids, time_steps)].split(self._sizes, dim=1)
        values = {name: part.unflatten(1, shape) for (name, shape), part in zip(self._shapes.items(), parts, strict=True)}
        moving = (time_steps >= 0).unsqueeze(1)
        return values | {name: values[name] * moving for name in self.VELOCITIES}

    def reference(self, clip_ids: Tensor, time_steps: Tensor) -> ReferenceFrame:
        values = self.lookup(clip_ids, time_steps)
        following = self._pen[self.frame_ids(clip_ids, time_steps + 1)]
        future5 = self._pen[self.frame_ids(clip_ids, time_steps + 5)]
        future10 = self._pen[self.frame_ids(clip_ids, time_steps + 10)]
        return ReferenceFrame(
            **values,
            next_pen_pos_palm=following[:, :3],
            next_pen_axis_palm=following[:, 3:],
            future5_pen_pos_palm=future5[:, :3],
            future5_pen_axis_palm=future5[:, 3:],
            future10_pen_pos_palm=future10[:, :3],
            future10_pen_axis_palm=future10[:, 3:],
        )

    def completed(self, clip_ids: Tensor, time_steps: Tensor) -> Tensor:
        return time_steps >= self.lengths[clip_ids] - 1


class TorchStartStates:
    """GPU version of :class:`StartStates`, with a random state for frames that have several."""

    def __init__(self, states: StartStates, device: str | torch.device):
        library = states.library
        self.starts, self.lengths, self.first, self.count, self.nearest = (
            torch.as_tensor(x, device=device) for x in (library.starts, library.lengths, states.first, states.count, states.nearest)
        )
        self.varied, self._sizes = states.varied, list(ARRAYS.values())
        table = np.concatenate([states.arrays[name] for name in ARRAYS], axis=1)
        self._table = torch.as_tensor(table, dtype=torch.float32, device=device)

    def _frame_ids(self, clip_ids: Tensor, steps: Tensor) -> Tensor:
        return self.starts[clip_ids] + torch.minimum(steps.clamp(min=0), self.lengths[clip_ids] - 1)

    def choose(self, clip_ids: Tensor, steps: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Steps moved to the nearest earlier frame with a state, and one state of each."""
        steps = torch.where(steps > 0, self.nearest[self._frame_ids(clip_ids, steps)], steps)
        frames = self._frame_ids(clip_ids, steps)
        rows = self.first[frames]
        if self.varied:
            count = self.count[frames]  # float32 can round up to the count.
            rows = rows + torch.minimum((torch.rand(len(rows), device=rows.device) * count).long(), count - 1)
        return steps, self.rows(rows, steps)

    def rows(self, rows: Tensor, steps: Tensor) -> dict[str, Tensor]:
        values = dict(zip(ARRAYS, self._table[rows].split(self._sizes, dim=1), strict=True))
        moving = (steps >= 0).unsqueeze(1)
        return values | {name: values[name] * moving for name in VELOCITIES}


class TorchEvaluationStarts:
    """Hands every environment its next start of ``evaluation_start`` in place of the sampler."""

    def __init__(self, lengths: Tensor, num_envs: int):
        self.lengths, self.num_envs = lengths, num_envs
        self.index = torch.arange(num_envs, device=lengths.device)

    def sample(self, env_ids: Tensor) -> tuple[Tensor, Tensor]:
        clip_ids, steps = evaluation_start(self.index[env_ids], self.lengths)
        self.index[env_ids] += self.num_envs
        return clip_ids, steps.long()


class TorchStartSampler:
    """GPU version of :class:`AdaptiveStartSampler`, which defines the bins and the update rule.

    The state is only ever changed in place, so that ``state`` can be saved and restored.
    """

    def __init__(self, lengths: np.ndarray, dt: float, spec: AdaptiveSamplingSpec, device: str | torch.device):
        layout = AdaptiveStartSampler(lengths, dt, spec)
        self.spec, self.dt, self.stride, self.num_bins = spec, dt, layout.stride, layout.num_bins
        for name in ("slots", "first", "clips", "starts", "widths", "neighbors", "weights", "scores", "trials", "failures"):
            setattr(self, name, torch.as_tensor(getattr(layout, name), device=device))
        self.steps = 0

    @property
    def state(self) -> tuple[Tensor, ...]:
        return self.scores, self.trials, self.failures

    def bin_ids(self, clip_ids: Tensor, time_steps: Tensor) -> Tensor:
        local = torch.minimum(time_steps.clamp(min=0), self.slots[clip_ids] - 1)
        return self.first[clip_ids] + local // self.stride

    def record(self, clip_ids: Tensor, start_steps: Tensor, end_steps: Tensor, failed: Tensor, valid: Tensor) -> None:
        """Credit the ``valid`` rows. A mask avoids the GPU synchronization of selecting them."""
        begin, last = self.bin_ids(clip_ids, start_steps), self.bin_ids(clip_ids, end_steps)
        one = valid.to(self.trials.dtype)
        delta = torch.zeros(self.num_bins + 1, dtype=one.dtype, device=one.device)
        delta.index_add_(0, begin, one).index_add_(0, last + 1, one, alpha=-1)
        self.trials += delta[:-1].cumsum(0)
        self.failures.index_add_(0, last, one * failed)

    def tick(self) -> None:
        self.steps += 1
        if self.steps < self.spec.update_steps:
            return
        retention = self.spec.ema_decay**self.trials
        observed = self.failures / self.trials.clamp(min=1)
        self.scores.mul_(retention).add_((1 - retention) * observed)
        self.trials.zero_()
        self.failures.zero_()
        self.steps = 0

    def probabilities(self) -> Tensor:
        smoothed = (self.scores[self.neighbors] * self.weights).sum(dim=1)
        total, uniform = smoothed.sum(), 1.0 / self.num_bins
        mixed = (1 - self.spec.uniform_mix) * smoothed / total.clamp(min=1e-300) + self.spec.uniform_mix * uniform
        return torch.where(total > 0, mixed, uniform)

    def sample(self, count: int) -> tuple[Tensor, Tensor]:
        device = self.scores.device
        bins = torch.multinomial(self.probabilities(), count, replacement=True)
        steps = self.starts[bins] + (torch.rand(count, device=device) * self.widths[bins]).long()
        steps = torch.minimum(steps, self.starts[bins] + self.widths[bins] - 1)  # float32 can round up to the width.
        low, high = (round(seconds / self.dt) for seconds in self.spec.init_hold_s)
        held = torch.rand(count, device=device) < self.spec.init_hold_prob
        return self.clips[bins], torch.where(held, -torch.randint(low, high + 1, (count,), device=device), steps)


def align_pen_axis(axis: Tensor, ref_axis: Tensor) -> Tensor:
    return torch.where((axis * ref_axis).sum(-1, keepdim=True) < 0, -axis, axis)


def pen_axis_error(axis: Tensor, ref_axis: Tensor) -> Tensor:
    sine = torch.linalg.vector_norm(torch.linalg.cross(axis, ref_axis), dim=-1)
    return torch.atan2(sine, (axis * ref_axis).sum(-1).abs())


def pen_pose_features(pos: Tensor, axis: Tensor) -> Tensor:
    return torch.cat((task.POSITION_BOUND_M * torch.tanh(pos / task.POSITION_BOUND_M), axis), dim=-1)


def gaussian_score(error: Tensor, sigma: float) -> Tensor:
    return torch.exp(-torch.square(error / sigma))


class TorchTask:
    """The task functions of ``core.task_spec`` with their constants on one device."""

    def __init__(self, spec: task.PenSpinTaskSpec, device: str | torch.device):
        def constant(values) -> Tensor:
            return torch.tensor(np.asarray(values), dtype=torch.float32, device=device)

        self.spec = spec
        self.lower, self.upper = constant(hand.JOINT_LOWER), constant(hand.JOINT_UPPER)
        self.default_joint_pos, self.effort_limit = constant(hand.DEFAULT_JOINT_POS), constant(hand.EFFORT_LIMIT)
        self.kp, self.kv, self.velocity_limit = constant(hand.KP), constant(hand.KV), constant(hand.VELOCITY_LIMIT)
        self.action_scale, self.up_palm = constant(spec.action.scale), constant(hand.palm_rotation_w()[2])
        self.gravity_palm = constant(hand.gravity_dir_palm())
        self.distal_contact_idx = torch.tensor(hand.DISTAL_CONTACT_INDICES, dtype=torch.long, device=device)
        self.max_step_reward = spec.timing.control_dt * spec.reward.max_rate  # Every tracking term at 1, no penalty.

    def joint_target(self, action: Tensor, filtered: Tensor, ref_joint_pos: Tensor) -> tuple[Tensor, Tensor]:
        spec = self.spec.action
        filtered = (1 - spec.ema_alpha) * filtered + spec.ema_alpha * action.clamp(-1, 1) * self.action_scale
        base = ref_joint_pos if spec.mode == "residual_ref" else self.default_joint_pos
        return torch.clamp(base + filtered, self.lower, self.upper), filtered

    def drive_torque(self, target: Tensor, joint_pos: Tensor, joint_vel: Tensor) -> Tensor:
        """Torque of the position drives in the current state, after the effort limit."""
        torque = self.kp * (target - joint_pos) - self.kv * joint_vel
        return torch.clamp(torque, -self.effort_limit, self.effort_limit)

    def observation_terms(
        self,
        state: task.PenSpinState,
        ref: ReferenceFrame,
        *,
        dr_encoded: Tensor | None = None,
        encoder_bias: Tensor | None = None,
        pen_radius: Tensor | None = None,
        pen_half_length: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """All 29 unscaled, unclipped observation terms matching ``core.task_spec.compute_observation_terms``."""
        pen, axis = self.spec.pen, align_pen_axis(state.pen_axis_palm, ref.pen_axis_palm)
        count, device = state.joint_pos.shape[0], state.joint_pos.device
        q_true = state.joint_pos
        q_meas = q_true if encoder_bias is None else q_true + encoder_bias
        q_target = q_true if state.joint_target is None else state.joint_target

        offset = state.fingertip_pos_palm - state.pen_pos_palm.unsqueeze(1)
        shaft = state.pen_axis_palm.unsqueeze(1)
        if pen_radius is not None and pen_half_length is not None:
            reach = pen_half_length[:, None, None]
            along = torch.clamp((offset * shaft).sum(-1, keepdim=True), -reach, reach)
            tip_dist = torch.linalg.vector_norm(offset - along * shaft, dim=-1) - pen_radius[:, None]
        else:
            along = (offset * shaft).sum(-1, keepdim=True).clamp(-pen.half_length, pen.half_length)
            tip_dist = torch.linalg.vector_norm(offset - along * shaft, dim=-1) - pen.radius

        if state.hand_link_contact_force is not None:
            link_force = state.hand_link_contact_force
            link_binary = (link_force > task.CONTACT_FORCE_THRESHOLD_N).to(torch.float32)
            tip_force = link_force[:, self.distal_contact_idx]
            tip_binary = link_binary[:, self.distal_contact_idx]
        elif state.fingertip_contact_force is not None:
            tip_force = state.fingertip_contact_force
            link_force = torch.zeros((count, hand.NUM_HAND_CONTACT_LINKS), dtype=torch.float32, device=device)
            link_force[:, self.distal_contact_idx] = tip_force
            link_binary = (link_force > task.CONTACT_FORCE_THRESHOLD_N).to(torch.float32)
            tip_binary = link_binary[:, self.distal_contact_idx]
        else:
            link_force = torch.zeros((count, hand.NUM_HAND_CONTACT_LINKS), dtype=torch.float32, device=device)
            tip_force = torch.zeros((count, len(hand.FINGERS)), dtype=torch.float32, device=device)
            tip_binary = (tip_dist < task.CONTACT_DIST_THRESHOLD_M).to(torch.float32)
            link_binary = torch.zeros((count, hand.NUM_HAND_CONTACT_LINKS), dtype=torch.float32, device=device)
            link_binary[:, self.distal_contact_idx] = tip_binary

        gravity_palm = self.gravity_palm.expand(count, 3)

        dr_vec = (
            dr_encoded
            if dr_encoded is not None
            else torch.zeros((count, DR_PRIVILEGED_DIM), dtype=torch.float32, device=device)
        )
        wrench = (
            state.disturbance_wrench_palm
            if state.disturbance_wrench_palm is not None
            else torch.zeros((count, 6), dtype=torch.float32, device=device)
        )

        return {
            "joint_pos_rel": q_meas - self.default_joint_pos,
            "joint_vel": state.joint_vel,
            "joint_tracking_err": q_target - q_meas,
            "actuator_torque_norm": state.actuator_torque / self.effort_limit,
            "last_action": state.action,
            "gravity_palm": gravity_palm,
            "pen_pose_features": pen_pose_features(state.pen_pos_palm, axis),
            "pen_lin_vel_palm": state.pen_lin_vel_palm,
            "pen_ang_vel_palm": state.pen_ang_vel_palm,
            "fingertip_pos_palm": state.fingertip_pos_palm.flatten(1),
            "fingertip_pen_dist": tip_dist,
            "hand_link_contact_binary": link_binary,
            "ref_active_joint_pos": ref.joint_pos,
            "active_joint_pos_err": q_meas - ref.joint_pos,
            "ref_pen_pose_features": pen_pose_features(ref.pen_pos_palm, ref.pen_axis_palm),
            "ref_pen_pose_next": pen_pose_features(ref.next_pen_pos_palm, ref.next_pen_axis_palm),
            "ref_pen_pose_future5": pen_pose_features(ref.future5_pen_pos_palm, ref.future5_pen_axis_palm),
            "ref_pen_pose_future10": pen_pose_features(ref.future10_pen_pos_palm, ref.future10_pen_axis_palm),
            "ref_pen_ang_vel_palm": ref.pen_ang_vel_palm,
            "pen_pos_err": state.pen_pos_palm - ref.pen_pos_palm,
            "pen_axis_err": pen_axis_error(state.pen_axis_palm, ref.pen_axis_palm).unsqueeze(1),
            "prev_action": state.prev_action,
            "passive_joint_pos": state.passive_joint_pos,
            "fingertip_pos_err": (state.fingertip_pos_palm - ref.fingertip_pos_palm).flatten(1),
            "hand_link_contact_force": link_force,
            "dr_params": dr_vec,
            "disturbance_wrench_palm": wrench,
            "fingertip_contact_binary": tip_binary,
            "fingertip_contact_force": tip_force,
        }

    def reward_terms(self, state: task.PenSpinState, ref: ReferenceFrame) -> dict[str, Tensor]:
        spec, norm = self.spec.reward, torch.linalg.vector_norm
        load = state.actuator_torque.abs() / self.effort_limit
        excess = (load - spec.torque_excess_threshold).clamp(min=0) / (1 - spec.torque_excess_threshold)
        joint_error = (state.joint_pos - ref.joint_pos).abs() / (self.upper - self.lower)
        displacement = state.pen_pos_palm - ref.pen_pos_palm
        tilt = spec.pen_axis_point_radius_m * (align_pen_axis(state.pen_axis_palm, ref.pen_axis_palm) - ref.pen_axis_palm)
        point_error = 0.5 * (norm(displacement + tilt, dim=-1) + norm(displacement - tilt, dim=-1))
        tip_error = norm(state.fingertip_pos_palm - ref.fingertip_pos_palm, dim=-1)
        return {
            "pen_pos": gaussian_score(norm(displacement, dim=-1), spec.pen_pos_sigma_m),
            "pen_axis": gaussian_score(point_error, spec.pen_axis_sigma_m),
            "fingertip_pos": gaussian_score(tip_error, spec.fingertip_sigma_m).mean(-1),
            "joint_pos": gaussian_score(joint_error, spec.joint_sigma).mean(-1),
            "action_rate": torch.square(state.action - state.prev_action).sum(-1),
            "action_accel": torch.square(state.action - 2 * state.prev_action + state.prev_prev_action).sum(-1),
            "torque": torch.square(load).sum(-1),
            "torque_excess": torch.square(excess).sum(-1),
            "mech_power": (state.actuator_torque * state.joint_vel).abs().sum(-1),
            "self_collision": state.self_collisions.float(),
        }

    def step_reward(self, terms: dict[str, Tensor]) -> Tensor:
        """Weighted sum of ``reward_terms`` for one control step. Terms that are not finite count as zero."""
        dt, weights = self.spec.timing.control_dt, self.spec.reward.weights()
        weighted = [dt * weights[name] * torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0) for name, value in terms.items()]
        return torch.stack(weighted).sum(dim=0)

    def terminations(
        self, state: task.PenSpinState, ref: ReferenceFrame, clip_completed: Tensor, episode_steps: Tensor, max_episode_steps: int
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """``(terminated, truncated, conditions)``. The step limit is an argument, because JAXBL can override it."""
        limits = self.spec.termination
        observed = (state.joint_pos, state.joint_vel, state.pen_pos_palm, state.pen_axis_palm, state.pen_lin_vel_palm, state.pen_ang_vel_palm)
        finite = torch.isfinite(torch.cat(observed, dim=1)).all(dim=1)
        fast = (torch.cat((state.pen_lin_vel_palm, state.joint_vel), dim=1).abs() > limits.max_speed).any(dim=1)
        conditions = {
            "unstable": ~finite | fast,
            "pen_pos_limit": torch.linalg.vector_norm(state.pen_pos_palm - ref.pen_pos_palm, dim=-1) > limits.pen_pos_err_m,
            "pen_axis_limit": pen_axis_error(state.pen_axis_palm, ref.pen_axis_palm) >= limits.pen_axis_err_rad,
            "dropped": state.pen_pos_palm @ self.up_palm < -limits.drop_below_palm_m,
        }
        terminated = torch.stack(tuple(conditions.values())).any(dim=0)
        conditions["clip_completed"] = clip_completed
        conditions["time_out"] = episode_steps >= max_episode_steps
        return terminated, (clip_completed | conditions["time_out"]) & ~terminated, conditions
