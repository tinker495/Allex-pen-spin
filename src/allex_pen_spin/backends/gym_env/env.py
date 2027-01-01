"""ALLEX pen spinning in CPU MuJoCo. The task itself is defined by ``core.task_spec``."""

from __future__ import annotations

import copy
import itertools
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final

# MuJoCo selects its OpenGL backend when it is imported. Workers and servers often have no display.
os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np

from ...core import allex_hand as hand
from ...core import task_spec as task
from ...core.dr_spec import NOMINAL_DR, DisturbancePulseTracker, EpisodeDRParams, PenSpinDRSpec, sample_dr_params
from ...core.motion import AdaptiveStartSampler, ReferenceFrame
from ...core.pen import PEN_BODY_NAME, PEN_GEOM_NAME, PEN_JOINT_NAME, PenSpec
from ...core.rotations import quat_multiply, quat_to_matrix
from ...core.start_states import ACTION_ARRAYS, evaluation_start
from .resources import ClipSelection, ensure_assets, load_library, load_start_states

PALM_ROTATION = hand.palm_rotation_w()  # maps palm vectors to the world
PALM_POSITION = np.asarray(hand.PALM_POS_W)
ACTIVE, PASSIVE = list(hand.ACTIVE_IN_FULL), list(hand.PASSIVE_IN_FULL)
DISTAL_CONTACT_INDICES: Final = list(hand.DISTAL_CONTACT_INDICES)
PEN_CAPS: Final = {"pen_front_cap": 1.0, "pen_back_cap": -1.0}  # Visual geoms at the ends of the shaft.


def _no_action() -> np.ndarray:
    return np.zeros((1, hand.NUM_ACTIVE))


@dataclass
class _Episode:
    """Everything that changes between resets, apart from the simulator state."""

    clip_id: int
    start_step: int
    time_step: int  # Clip frame of the current observation. Negative while the first frame is held.
    pen_axis: np.ndarray
    joint_target: np.ndarray = field(default_factory=_no_action)
    steps: int = 0
    finished: bool = False
    spin_rad: float = 0.0
    filtered: np.ndarray = field(default_factory=_no_action)
    action: np.ndarray = field(default_factory=_no_action)
    prev_action: np.ndarray = field(default_factory=_no_action)
    prev_prev_action: np.ndarray = field(default_factory=_no_action)
    reward_sums: dict[str, float] = field(default_factory=lambda: dict.fromkeys(task.RewardSpec.TERMS, 0.0))
    error_sums: dict[str, float] = field(default_factory=dict)
    peak_speed_ratio: float = 0.0
    dr: EpisodeDRParams | None = None


class AllexPenSpinGymEnv(gym.Env):
    """One hand and one pen, with Dict observations ``actor`` (187) and ``critic`` (340).

    ``fixed_start_frame`` turns off random starts. Every episode then begins at this frame, and the clips
    take turns, beginning with clip ``seed % number of clips``. ``fixed_clip`` limits the task to one clip.
    ``clip_names`` and ``clip_dir`` choose the clips as in ``load_library``. ``start_states`` is a recording of
    ``core.start_states`` for the episodes that start inside a clip. Without it, they start on the clip.
    ``reset(options={"clip": name, "frame": k})`` selects the start of a single episode.
    ``randomize_physics`` draws one pen per seed and shifts it along and about its axis at each reset.

    An episode tracks one clip and truncates at its last frame.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        coupling_mode: hand.CouplingMode = "quartic",
        clip_names: ClipSelection = None,
        clip_dir: Path | str | None = None,
        randomize_physics: bool = False,
        obs_noise: bool = True,
        fixed_clip: str | int | None = None,
        fixed_start_frame: int | None = None,
        start_states: Path | str | None = None,
        camera_name: str = "demo",
        render_width: int = 640,
        render_height: int = 480,
        show_ghost_target: bool = False,
        task_spec: task.PenSpinTaskSpec = task.DEFAULT_TASK,
        dr_spec: PenSpinDRSpec = NOMINAL_DR,
    ):
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode must be None or 'rgb_array', got {render_mode!r}")
        if randomize_physics and dr_spec.enabled:
            raise ValueError("Cannot enable both legacy randomize_physics=True and dr_spec.enabled=True")
        self.render_mode = render_mode
        self.task_spec, self.obs_noise, self.dr_spec = task_spec, obs_noise, dr_spec
        self.randomize_physics, self.fixed_start_frame = randomize_physics, fixed_start_frame
        self.camera_name, self.render_width, self.render_height = camera_name, render_width, render_height
        self.show_ghost_target = show_ghost_target
        self.library = load_library(
            clip_names, coupling_mode, fixed_clip=fixed_clip, fixed_start_frame=fixed_start_frame, clip_dir=clip_dir
        )
        if not np.isclose(self.library.dt, task_spec.timing.control_dt):
            raise ValueError(f"The clips have a frame interval of {self.library.dt} s, but control runs at {task_spec.timing.control_dt} s")
        self.starts = load_start_states(self.library, start_states)
        self.sampler = AdaptiveStartSampler(self.library.lengths, self.library.dt, task_spec.sampling)
        self.pulses = DisturbancePulseTracker(1, dr_spec.disturbance)
        # Reward ceilings of one step and of every clip played from its first to its last frame.
        self.max_step_reward = task_spec.timing.control_dt * task_spec.reward.max_rate
        self.max_clip_returns = (self.library.lengths - 1) * self.max_step_reward
        self.observation_space = gym.spaces.Dict(
            {
                "actor": gym.spaces.Box(-np.inf, np.inf, (task.ACTOR_OBS_DIM,), np.float32),
                "critic": gym.spaces.Box(-np.inf, np.inf, (task.CRITIC_OBS_DIM,), np.float32),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (task_spec.action.dim,), np.float32)
        self.reward_terms: dict[str, float] = {}  # Weighted terms of the latest step.
        self.conditions: dict[str, bool] = {}
        self._scene_path = str(ensure_assets(coupling_mode).pen_scene_mjcf)
        self._renderer: mujoco.Renderer | None = None
        self._episode: _Episode | None = None
        self._next_clip = 0
        self._evaluation: Iterator[int] | None = None  # Numbers of the coming evaluation episodes.
        self._pen_drawn = False
        self._load_model(mujoco.MjSpec.from_file(self._scene_path), task_spec.pen)

    # --- Simulator --------------------------------------------------------------------------------
    def _load_model(self, scene: mujoco.MjSpec, pen: PenSpec) -> None:
        self._close_renderer()
        timing = self.task_spec.timing
        scene.option.timestep = timing.sim_dt
        # MuJoCo would restart a diverged simulation from its default pose. Let the task terminate instead.
        scene.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self.model = model = scene.compile()
        self.data = mujoco.MjData(model)
        self._scratch_data = mujoco.MjData(model)
        self.pen = pen
        joints = [model.joint(name) for name in hand.JOINT_NAMES]
        self._joint_qpos = np.array([joint.qposadr[0] for joint in joints])
        self._joint_dofs = np.array([joint.dofadr[0] for joint in joints])
        self._actuators = np.array([model.actuator(name).id for name in hand.ACTUATOR_NAMES])
        self._fingertips = np.array([model.site(name).id for name in hand.FINGERTIP_NAMES])
        pen_joint = model.joint(PEN_JOINT_NAME)
        self._pen_body = model.body(PEN_BODY_NAME).id
        self._pen_qpos, self._pen_dof = int(pen_joint.qposadr[0]), int(pen_joint.dofadr[0])
        self._contact_link_of = np.full(model.nbody, -1)  # Index into HAND_CONTACT_LINK_NAMES (16 links).
        self._contact_link_of[[model.body(name).id for name in hand.HAND_CONTACT_LINK_NAMES]] = np.arange(
            hand.NUM_HAND_CONTACT_LINKS
        )
        hand_root = model.body(hand.MOUNT_LINK_NAME).id
        mount = {model.body(name).id for name in (hand.MOUNT_LINK_NAME, *hand.MOUNT_CHAIN)}
        self._is_hand = np.zeros(model.nbody, dtype=bool)
        for body in range(hand_root, model.nbody):  # Parents precede their children.
            self._is_hand[body] = body == hand_root or self._is_hand[model.body_parentid[body]]
        self._is_finger = self._is_hand & ~np.isin(np.arange(model.nbody), list(mount))
        self._nominal = {name: getattr(model, name).copy() for name in ("geom_size", "geom_pos")}

    def _apply_dr(self, dr: EpisodeDRParams) -> None:
        """Write the parameters into the model. Every value is absolute, so the order of calls does not matter."""
        model, dofs, actuators = self.model, self._joint_dofs[ACTIVE], self._actuators
        model.dof_frictionloss[dofs] = dr.effective_frictionloss[0]
        model.dof_damping[dofs] = dr.effective_damping[0]
        model.dof_armature[dofs] = dr.effective_armature[0]
        model.actuator_gainprm[actuators, 0] = dr.effective_kp[0]
        model.actuator_biasprm[actuators, 1] = -dr.effective_kp[0]
        model.actuator_biasprm[actuators, 2] = -dr.effective_kv[0]
        body, shaft = self._pen_body, model.geom(PEN_GEOM_NAME).id
        model.body_mass[body] = dr.mass_kg[0]
        model.body_ipos[body] = (dr.com_axial_m[0], 0.0, 0.0)
        principal = quat_to_matrix(model.body_iquat[body])  # The compiler sorts the principal axes.
        model.body_inertia[body] = np.square(principal).T @ dr.pen_inertia_diag[0]
        model.geom_friction[shaft, :2] = dr.sliding_friction[0], dr.torsional_friction[0]
        grown = np.array((dr.pen_radius_m[0], 0.5 * dr.length_m[0], 0.0)) - self._nominal["geom_size"][shaft]
        for name, end in {PEN_GEOM_NAME: 0.0, **PEN_CAPS}.items():
            geom = model.geom(name).id
            size = self._nominal["geom_size"][geom] + grown * (1.0, end == 0.0, 0.0)
            model.geom_size[geom], model.geom_rbound[geom] = size, np.hypot(size[0], size[1])
            model.geom_aabb[geom, 3:] = size[0], size[0], size[1]
            model.geom_pos[geom] = self._nominal["geom_pos"][geom] + (end * grown[1], 0.0, 0.0)
        # Use scratch MjData so mj_setConst refreshes inverse weights without clobbering self.data poses.
        mujoco.mj_setConst(model, self._scratch_data)

    def _write_drive(self, target: np.ndarray, dr: EpisodeDRParams | None = None) -> None:
        """The motor controller closes its loop on the biased encoder, so it settles at ``target - bias``."""
        if self.dr_spec.enabled:
            params = dr if dr is not None else (self._episode.dr if self._episode is not None else None)
            if params is not None:
                drive = target - params.encoder_bias_rad[0]
                self.data.ctrl[self._actuators] = np.clip(drive, hand.JOINT_LOWER, hand.JOINT_UPPER)
                return
        self.data.ctrl[self._actuators] = target

    def _draw_pen(self) -> None:
        """Recompile the scene with a random pen, because many model constants depend on its size and mass."""
        rng, ranges, nominal = self.np_random, self.task_spec.pen.randomization, self.task_spec.pen
        _, twist, roll = nominal.contact.friction
        friction = (
            rng.uniform(*ranges.sliding_friction),
            twist * np.exp(rng.uniform(*np.log(ranges.torsional_friction_scale))),
            roll * np.exp(rng.uniform(*np.log(ranges.rolling_friction_scale))),
        )
        pen = replace(
            nominal,
            length=rng.uniform(*ranges.length_m),
            radius=0.5 * rng.uniform(*ranges.diameter_m),
            mass=rng.uniform(*ranges.mass_kg),
            contact=replace(nominal.contact, friction=friction),
        )
        scene = mujoco.MjSpec.from_file(self._scene_path)
        half, shaft = pen.half_length, scene.geom(PEN_GEOM_NAME)
        shaft.fromto, shaft.size[0], shaft.friction = (-half, 0, 0, half, 0, 0), pen.radius, friction
        for name, sign in (("pen_front_cap", 1), ("pen_back_cap", -1)):
            cap = scene.geom(name)
            band = abs(cap.fromto[3] - cap.fromto[0])
            cap.fromto = (sign * (half - band), 0, 0, sign * (half + 3e-4), 0, 0)
            cap.size[0] = pen.radius + 3e-4
        body = scene.body(PEN_BODY_NAME)
        body.explicitinertial, body.mass, body.inertia = True, pen.mass, pen.diagonal_inertia
        body.ipos = (rng.uniform(*ranges.com_axial_m), *rng.uniform(*ranges.com_radial_m, size=2))
        body.iquat = (1, 0, 0, 0)
        self._load_model(scene, pen)

    def _write_start(self, start: dict[str, np.ndarray], dr: EpisodeDRParams | None = None) -> None:
        """Put the hand, the pen and the drives into one state of ``StartStates.lookup``."""
        data, start = self.data, {name: value[0] for name, value in start.items()}
        pen_quat, position = start["pen_quat_palm"], start["pen_pos_palm"]
        if self.randomize_physics:
            ranges = self.task_spec.pen.randomization
            position = position + self.np_random.uniform(*ranges.reset_axial_slide_m) * quat_to_matrix(pen_quat)[:, 0]
            half = 0.5 * self.np_random.uniform(*ranges.reset_axial_twist_rad)
            pen_quat = quat_multiply(pen_quat, (np.cos(half), np.sin(half), 0.0, 0.0))
        mujoco.mj_resetData(self.model, data)
        data.qpos[self._joint_qpos[ACTIVE]], data.qpos[self._joint_qpos[PASSIVE]] = start["joint_pos"], start["passive_joint_pos"]
        data.qvel[self._joint_dofs[ACTIVE]], data.qvel[self._joint_dofs[PASSIVE]] = start["joint_vel"], start["passive_joint_vel"]
        q, v = self._pen_qpos, self._pen_dof
        data.qpos[q : q + 3] = PALM_POSITION + PALM_ROTATION @ position
        data.qpos[q + 3 : q + 7] = quat_multiply(hand.PALM_QUAT_W, pen_quat)
        data.qvel[v : v + 3] = PALM_ROTATION @ start["pen_lin_vel_palm"]
        # A free joint stores the angular velocity in the frame of the body.
        data.qvel[v + 3 : v + 6] = quat_to_matrix(pen_quat).T @ start["pen_ang_vel_palm"]
        self._write_drive(start["joint_target"], dr)
        mujoco.mj_forward(self.model, data)

    def _contacts(self) -> tuple[np.ndarray, int]:
        """Net force (N) of the pen on all 16 hand links (``HAND_CONTACT_LINK_NAMES``), and self-collision count."""
        model, data = self.model, self.data
        bodies = model.geom_bodyid[data.contact.geom[: data.ncon]]
        links = np.unique(bodies[self._is_hand[bodies].all(axis=1)])
        force, wrench = np.zeros((hand.NUM_HAND_CONTACT_LINKS, 3)), np.empty(6)
        for index in np.flatnonzero((bodies == self._pen_body).any(axis=1)):
            link = self._contact_link_of[bodies[index]].max()
            if link >= 0:
                mujoco.mj_contactForce(model, data, index, wrench)
                sign = 1.0 if bodies[index, 0] == self._pen_body else -1.0
                force[link] += sign * wrench[:3] @ data.contact.frame[index].reshape(3, 3)
        return np.linalg.norm(force, axis=1), int(self._is_finger[links].sum())

    def get_state(self) -> task.PenSpinState:
        """Current state as a batch of one. Body poses must be up to date, contacts are those last solved."""
        data, episode = self.data, self._episode
        joints, speeds = data.qpos[self._joint_qpos], data.qvel[self._joint_dofs]
        position, speed = data.qpos[self._pen_qpos :][:7], data.qvel[self._pen_dof :][:6]
        rotation = PALM_ROTATION.T @ quat_to_matrix(position[3:])
        # The PD law at the current state. MuJoCo's own forces belong to the state before the last substep.
        if self.dr_spec.enabled and episode.dr is not None:
            kp, kv = episode.dr.effective_kp[0], episode.dr.effective_kv[0]
        else:
            kp, kv = hand.KP, hand.KV
        torque = kp * (data.ctrl[self._actuators] - joints[ACTIVE]) - kv * speeds[ACTIVE]
        force, self_collisions = self._contacts()
        wrench = np.concatenate((self.pulses.force_palm, self.pulses.torque_palm), axis=1)
        return task.PenSpinState(
            joint_pos=joints[None, ACTIVE],
            joint_vel=speeds[None, ACTIVE],
            passive_joint_pos=joints[None, PASSIVE],
            fingertip_pos_palm=((data.site_xpos[self._fingertips] - PALM_POSITION) @ PALM_ROTATION)[None],
            pen_pos_palm=((position[:3] - PALM_POSITION) @ PALM_ROTATION)[None],
            pen_axis_palm=rotation[None, :, 0],
            pen_lin_vel_palm=(speed[:3] @ PALM_ROTATION)[None],
            pen_ang_vel_palm=(rotation @ speed[3:])[None],
            actuator_torque=np.clip(torque, -hand.EFFORT_LIMIT, hand.EFFORT_LIMIT)[None],
            action=episode.action,
            prev_action=episode.prev_action,
            prev_prev_action=episode.prev_prev_action,
            self_collisions=np.array([self_collisions]),
            joint_target=episode.joint_target,
            fingertip_contact_force=force[None, DISTAL_CONTACT_INDICES],
            disturbance_wrench_palm=wrench,
            hand_link_contact_force=force[None],
        )

    # --- Gymnasium interface ----------------------------------------------------------------------
    def _choose_start(self, options: dict[str, Any]) -> tuple[int, int]:
        if "clip" in options:
            return self.library.names.index(options["clip"]), int(options.get("frame", 0))
        if self._evaluation is not None and self.fixed_start_frame is None:
            clip_id, step = evaluation_start(next(self._evaluation), self.library.lengths)
            return int(clip_id), int(step)
        if self.fixed_start_frame is None:
            clip_ids, steps = self.sampler.sample(1, self.np_random)
            return int(clip_ids[0]), int(steps[0])
        clip_id, self._next_clip = self._next_clip, (self._next_clip + 1) % self.library.num_clips
        return clip_id, self.fixed_start_frame

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._next_clip = seed % self.library.num_clips
        if self.randomize_physics and (seed is not None or not self._pen_drawn):
            self._draw_pen()
            self._pen_drawn = True
        dr: EpisodeDRParams | None = None
        if self.dr_spec.enabled:
            dr = sample_dr_params(self.dr_spec, 1, self.np_random)
            self._apply_dr(dr)
            self.pen = replace(
                self.task_spec.pen,
                length=float(dr.length_m[0]),
                radius=float(dr.pen_radius_m[0]),
                mass=float(dr.mass_kg[0]),
            )
            self.pulses.reset()
        clip_id, step = self._choose_start(options or {})
        clip_ids = np.array([clip_id])
        steps = self.starts.nearest_step(clip_ids, np.array([step]))
        start = self.starts.lookup(clip_ids, steps, self.np_random.random(1) if self.starts.varied else 0.0)
        ref, step = self.library.reference(clip_ids, steps), int(steps[0])
        self._write_start(start, dr)
        self._episode = _Episode(
            clip_id,
            step,
            step,
            pen_axis=quat_to_matrix(start["pen_quat_palm"][0])[:, 0],
            dr=dr,
            **{name: start[name] for name in ACTION_ARRAYS},
        )
        self.reward_terms, self.conditions = {}, {}
        state = self.get_state()
        return self._observe(state, ref), self._metrics(state, ref) | self._reward_fractions()

    def step(self, action):
        episode, spec = self._episode, self.task_spec
        if episode is None or episode.finished:
            raise gym.error.ResetNeeded("Call reset() before step()")
        episode.prev_prev_action, episode.prev_action = episode.prev_action, episode.action
        episode.action = np.clip(np.asarray(action, dtype=np.float64).reshape(1, -1), -1.0, 1.0)
        clip_ids, steps = np.array([episode.clip_id]), np.array([episode.time_step + 1])
        ref = self.library.reference(clip_ids, steps)
        target, episode.filtered = task.compute_joint_target(episode.action, episode.filtered, ref.joint_pos, spec.action)
        episode.joint_target = target.copy()
        self._write_drive(target[0])
        mujoco.mj_step(self.model, self.data, spec.timing.decimation)
        mujoco.mj_kinematics(self.model, self.data)  # mj_step leaves body poses one substep behind qpos.
        episode.steps += 1

        state = self.get_state()
        _, weighted = task.compute_rewards(state, ref, spec)
        self.reward_terms = {name: _finite(value[0]) for name, value in weighted.items()}
        terminated, truncated, conditions = task.compute_terminations(
            state, ref, self.library.completed(clip_ids, steps), np.array([episode.steps]), spec
        )
        terminated, truncated = bool(terminated[0]), bool(truncated[0])
        self.conditions = {name: bool(value[0]) for name, value in conditions.items()}

        episode.time_step += 1  # The next observation starts at the frame that was just compared.
        episode.finished = terminated or truncated
        self.sampler.tick()
        if episode.finished:
            self.sampler.record(clip_ids, np.array([episode.start_step]), steps, np.array([terminated]))
        episode.spin_rad += _angle(episode.pen_axis, state.pen_axis_palm[0])
        episode.pen_axis = state.pen_axis_palm[0]
        if self.dr_spec.enabled and self.dr_spec.disturbance.enabled:
            _, force, torque = self.pulses.step(self.np_random)
            self.data.xfrc_applied[self._pen_body] = (*(PALM_ROTATION @ force[0]), *(PALM_ROTATION @ torque[0]))
            state = replace(state, disturbance_wrench_palm=np.concatenate((force, torque), axis=1))
        info = self._metrics(state, ref)
        self._accumulate(info)
        info |= self._reward_fractions()
        if episode.finished:
            info["log"] = self._episode_log(info)
        return self._observe(state, ref), sum(self.reward_terms.values()), terminated, truncated, info

    def _observe(self, state: task.PenSpinState, ref: ReferenceFrame) -> dict[str, np.ndarray]:
        dr = self._episode.dr if (self.dr_spec.enabled and self._episode is not None) else None
        bias = dr.encoder_bias_rad if dr is not None else None
        actor_terms = task.compute_observation_terms(
            state, ref, self.pen, dr_params=dr, dr_spec=self.dr_spec, encoder_bias_rad=bias
        )
        critic_terms = (
            actor_terms
            if bias is None
            else task.compute_observation_terms(
                state, ref, self.pen, dr_params=dr, dr_spec=self.dr_spec, encoder_bias_rad=None
            )
        )
        noise = self.np_random if self.obs_noise else None
        observation = {
            "actor": task.assemble_observation(actor_terms, task.ACTOR_OBSERVATIONS, noise)[0],
            "critic": task.assemble_observation(critic_terms, task.CRITIC_OBSERVATIONS)[0],
        }
        # A diverged state ends the episode, but its observation still reaches the replay buffer.
        return {name: np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0) for name, value in observation.items()}

    # --- Diagnostics ------------------------------------------------------------------------------
    def _metrics(self, state: task.PenSpinState, ref: ReferenceFrame) -> dict[str, Any]:
        """Tracking errors of this step. The spin is the path length of the raw pen axis."""
        episode = self._episode
        last = self.library.lengths[episode.clip_id] - 1
        values = {
            "pen_pos_err_mm": 1e3 * np.linalg.norm(state.pen_pos_palm - ref.pen_pos_palm),
            "pen_axis_err_deg": np.degrees(task.pen_axis_error(state.pen_axis_palm, ref.pen_axis_palm)[0]),
            "fingertip_err_mm": 1e3 * np.linalg.norm(state.fingertip_pos_palm - ref.fingertip_pos_palm, axis=-1).mean(),
            "joint_vel_max_ratio": np.max(np.abs(state.joint_vel) / hand.VELOCITY_LIMIT),
            "pen_spin_rad": episode.spin_rad,
            "clip_progress": np.clip(episode.time_step / last, 0.0, 1.0),
        }
        return {**{name: _finite(value) for name, value in values.items()}, "clip": self.library.names[episode.clip_id], "time_step": episode.time_step}

    def _accumulate(self, metrics: dict[str, Any]) -> None:
        episode = self._episode
        for name, value in self.reward_terms.items():
            episode.reward_sums[name] += value
        for name in ("pen_pos_err_mm", "pen_axis_err_deg", "fingertip_err_mm"):
            episode.error_sums[name] = episode.error_sums.get(name, 0.0) + metrics[name]
        episode.peak_speed_ratio = max(episode.peak_speed_ratio, metrics["joint_vel_max_ratio"])

    def _reward_fractions(self) -> dict[str, float]:
        """Return of the episode so far relative to its ceilings.

        ``reward_frac_of_max`` is the tracking quality of the steps taken, whatever their number.
        ``clip_return_frac_of_max`` also counts the part of the clip that was not reached. It stays below 1
        after a start inside the clip and can exceed 1 after an initial hold, which adds steps.
        """
        episode = self._episode
        total, ceiling = sum(episode.reward_sums.values()), float(self.max_clip_returns[episode.clip_id])
        return {
            "reward_frac_of_max": total / (max(episode.steps, 1) * self.max_step_reward),
            "clip_return_frac_of_max": total / ceiling,
            "max_possible_return": ceiling,
        }

    def _episode_log(self, metrics: dict[str, Any]) -> dict[str, float]:
        """Episode averages under the names that mjlab uses. JAXBL logs ``info["log"]``."""
        episode, duration = self._episode, self.task_spec.timing.episode_length_s
        summary = {name: total / episode.steps for name, total in episode.error_sums.items()}
        summary |= {"joint_vel_max_ratio": episode.peak_speed_ratio, "episode_steps": float(episode.steps)}
        summary |= {name: metrics[name] for name in ("pen_spin_rad", "clip_progress")} | self._reward_fractions()
        return {
            **{f"Episode_Reward/{name}": total / duration for name, total in episode.reward_sums.items()},
            **{f"Episode_Metrics/{name}": value for name, value in summary.items()},
            **{f"Episode_Termination/{name}": float(value) for name, value in self.conditions.items()},
        }

    # --- Rendering and evaluation -----------------------------------------------------------------
    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            gym.logger.warn("render() needs render_mode='rgb_array'")
            return None
        if self._renderer is None:
            try:
                self._renderer = mujoco.Renderer(self.model, self.render_height, self.render_width)
            except Exception as error:
                backend = os.environ["MUJOCO_GL"]
                raise RuntimeError(f"Offscreen rendering failed with MUJOCO_GL={backend}. Set it before MuJoCo is imported") from error
        self._renderer.update_scene(self.data, camera=self.camera_name)
        if self.show_ghost_target and self._episode is not None:
            from ...viz.ghost import add_ghost_pen_to_scene

            ref = self.library.reference(np.array([self._episode.clip_id]), np.array([self._episode.time_step]))
            add_ghost_pen_to_scene(self._renderer.scene, ref.pen_pos_palm[0], ref.pen_quat_palm[0])
        return self._renderer.render()

    @property
    def start_steps(self) -> np.ndarray:
        """Clip frame from which the present episode started, as a batch of one."""
        return np.array([self._episode.start_step])

    def start_evaluation(self, worker: int = 0, workers: int = 1) -> None:
        """Start the coming episodes from ``evaluation_start``, shared with ``workers - 1`` other environments."""
        self._evaluation = itertools.count(worker, workers)

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """Let JAXBL evaluate on this environment and then continue the interrupted episode."""
        saved = copy.deepcopy(
            (self._episode, self.sampler, self.pulses, self._np_random, self.reward_terms, self.conditions)
        )
        model, pen, state = self.model, self.pen, copy.copy(self.data)
        data, counters = self.data, (self._np_random_seed, self._next_clip, self._pen_drawn, self._evaluation)
        try:
            yield
        finally:
            if self.model is not model:  # A seeded reset drew another pen.
                self._close_renderer()
            self.model, self.data, self.pen = model, data, pen
            self._episode, self.sampler, self.pulses, self._np_random, self.reward_terms, self.conditions = saved
            self._np_random_seed, self._next_clip, self._pen_drawn, self._evaluation = counters
            if self.dr_spec.enabled and self._episode is not None and self._episode.dr is not None:
                self._apply_dr(self._episode.dr)
            mujoco.mj_copyData(data, model, state)

    def _close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def close(self) -> None:
        """Release the renderer. The environment stays usable, and ``render`` creates a new one."""
        self._close_renderer()


def _finite(value: float) -> float:
    """Zero instead of NaN or infinity, as in mjlab's reward manager."""
    return float(value) if math.isfinite(value) else 0.0


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return _finite(math.atan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))


__all__ = ["AllexPenSpinGymEnv"]
