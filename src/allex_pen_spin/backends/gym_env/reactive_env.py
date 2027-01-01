"""Blind reactive 3D pen spinning in CPU MuJoCo. The task itself is defined by ``core.blind_spec``.

One control step runs in this order, and the mjlab backend follows it::

    action            joint target -> 10 physics steps
    state             rewards, terminations and metrics, under the command that the actor saw
    events            vanish or reappear, disturbance pulse, new command
    frame             pushed into the history once, together with current blind extras and noise

Contacts are those of the last physics step. Observations are pure functions of what the step stored.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np

from ...core import allex_hand as hand
from ...core import blind_spec as blind
from ...core.dr_spec import NOMINAL_DR, DisturbancePulseTracker, EpisodeDRParams, sample_dr_params
from ...core.pen import PEN_BODY_NAME, PEN_GEOM_NAME, PEN_JOINT_NAME, PenSpec
from ...core.rotations import quat_conjugate, quat_multiply, quat_to_matrix
from .env import ACTIVE, DISTAL_CONTACT_INDICES, PALM_POSITION, PALM_ROTATION, PASSIVE, _angle, _finite
from .reactive_tasks import CRITIC_OBS_DIM, ReactiveOptions, start_grasps
from .resources import ensure_assets

PEN_CAPS = {"pen_front_cap": 1.0, "pen_back_cap": -1.0}  # Visual geoms at the ends of the shaft.
MEANS = ("omega_err_rad_s", "spin_rate_along_cmd")  # Metrics that are averaged over an episode.


@dataclass
class _Episode:
    """Everything that changes between resets, apart from the simulator and the trackers."""

    dr: EpisodeDRParams
    pen: PenSpec
    start_row: int  # Which of the start grasps this is.
    pen_axis: np.ndarray
    filtered: np.ndarray  # Commanded joint target, which is also the state of the action filter.
    action: np.ndarray
    prev_action: np.ndarray
    prev_prev_action: np.ndarray
    omega_ema_palm: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    current_proprio: np.ndarray | None = None  # Stored 81D blind extras (with noise) for pure _observe().
    state: blind.BlindPenSpinState | None = None  # The state that the current observation shows.
    steps: int = 0
    finished: bool = False
    spin_rad: float = 0.0
    peak_speed_ratio: float = 0.0
    reward_sums: dict[str, float] = field(default_factory=lambda: dict.fromkeys(blind.BlindRewardSpec.TERMS, 0.0))
    metric_sums: dict[str, float] = field(default_factory=lambda: dict.fromkeys(MEANS, 0.0))


class AllexReactiveGymEnv(gym.Env):
    """One blind hand and one pen that follows a 3D angular velocity command. See :class:`ReactiveOptions`.

    The observation is a Dict of ``actor`` (801D default: 12 dilated taps x 60D + 81D current blind extras)
    and ``critic`` (294D privileged). ``fixed_omega_cmd``, ``obs_noise`` and ``show_spin_axis`` may be
    changed between episodes, and ``set_omega_cmd`` changes the command of a running one.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        camera_name: str = "demo",
        render_width: int = 640,
        render_height: int = 480,
        **options: Any,
    ):
        if render_mode not in (None, *self.metadata["render_modes"]):
            raise ValueError(f"render_mode must be None or 'rgb_array', got {render_mode!r}")
        self.render_mode = render_mode
        self.camera_name, self.render_width, self.render_height = camera_name, render_width, render_height
        self.options = ReactiveOptions(**options)
        self.task_spec = spec = self.options.resolve()
        self.obs_noise, self.fixed_omega_cmd = self.options.obs_noise, self.options.fixed_omega_cmd
        self.show_spin_axis = self.options.show_spin_axis
        self.max_step_reward = spec.reward.max_step_reward(spec.timing.control_dt)
        self.max_possible_return = spec.reward.max_episode_reward(spec.timing.max_episode_steps, spec.timing.control_dt)
        shapes = {"actor": self.options.actor_obs_dim, "critic": CRITIC_OBS_DIM}
        self.observation_space = gym.spaces.Dict(
            {name: gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32) for name, dim in shapes.items()}
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (spec.action.dim,), np.float32)
        self.grasps = start_grasps(self.options)
        self.commands = blind.SpinCommandTracker(1, spec.command)
        self.vanish = blind.VanishReappearTracker(1, spec.vanish_reappear)
        self.pulses = DisturbancePulseTracker(1, spec.dr.disturbance)
        self.history = blind.ProprioHistoryBuffer(1, spec.history)
        self.reward_terms: dict[str, float] = {}  # Weighted terms of the latest step.
        self.conditions: dict[str, bool] = {}
        self._episode: _Episode | None = None
        self._renderer: mujoco.Renderer | None = None
        self._load_model()

    @property
    def omega_cmd_palm(self) -> np.ndarray:
        """Command that the next action should follow, in rad/s."""
        return self.commands.omega_cmd_palm[0].copy()

    def set_omega_cmd(self, omega_cmd: Sequence[float] | np.ndarray | None, *, lock: bool = True) -> None:
        """Follow another command (rad/s, palm frame) from the next step on. The episode and its history go on.

        With ``lock``, the command becomes ``fixed_omega_cmd``: it stays until another one is set, also in new episodes.
        Without it, the schedule of the task goes on and replaces the command when the next one is due. ``None`` removes
        the lock and keeps the current command until then.
        """
        if omega_cmd is None:
            self.fixed_omega_cmd = None
            return
        omega = blind.check_omega_cmd(omega_cmd).reshape(3)
        if lock:
            self.fixed_omega_cmd = tuple(omega.tolist())
        self.request_omega_cmd(omega)

    def request_omega_cmd(self, omega_cmd: Sequence[float] | np.ndarray, *, via_cradle: bool = True) -> None:
        """Change this episode's command without changing locks or advancing observation history."""
        self.commands.request_command(omega_cmd, via_cradle=via_cradle)
        omega = self.omega_cmd_palm
        if self._episode is not None:  # The next observation that somebody reads shows the new command.
            self._episode.state = replace(self._episode.state, omega_cmd_palm=omega[None].copy(), target_spin_dir=None)
            if self._episode.current_proprio is not None:
                self._episode.current_proprio[:, -blind.BLIND_ACTOR_CMD_DIM :] = (
                    omega * blind.OMEGA_CMD_OBS_SCALE
                ).astype(np.float32)

    # --- Simulator --------------------------------------------------------------------------------
    def _load_model(self) -> None:
        scene = mujoco.MjSpec.from_file(str(ensure_assets(self.options.coupling_mode).pen_scene_mjcf))
        scene.option.timestep = self.task_spec.timing.sim_dt
        # MuJoCo would restart a diverged simulation from its default pose. Let the task terminate instead.
        scene.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self.model = model = scene.compile()
        self.data = mujoco.MjData(model)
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
        root = model.body(hand.MOUNT_LINK_NAME).id
        mount = [model.body(name).id for name in (hand.MOUNT_LINK_NAME, *hand.MOUNT_CHAIN)]
        self._is_hand = model.body_rootid == model.body_rootid[root]
        self._is_finger = self._is_hand & ~np.isin(np.arange(model.nbody), mount)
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
        mujoco.mj_setConst(model, self.data)  # Inverse weights that scale the constraint forces.

    def _write_pen(self, pos: np.ndarray, quat: np.ndarray, lin_vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0)) -> None:
        """Place the pen. All arguments are in the palm frame."""
        q, v, data = self._pen_qpos, self._pen_dof, self.data
        data.qpos[q : q + 3] = PALM_POSITION + PALM_ROTATION @ pos
        data.qpos[q + 3 : q + 7] = quat_multiply(hand.PALM_QUAT_W, quat)
        data.qvel[v : v + 3] = PALM_ROTATION @ lin_vel
        # A free joint stores the angular velocity in the frame of the body.
        data.qvel[v + 3 : v + 6] = quat_to_matrix(quat).T @ ang_vel

    def _write_grasp(self) -> None:
        """The start grasp of the episode at rest, with a slightly displaced pen."""
        data, options, rng = self.data, self.options, self.np_random
        grasps, row = self.grasps, self._episode.start_row
        mujoco.mj_resetData(self.model, data)
        data.qpos[self._joint_qpos] = grasps.all_joint_pos[row]
        half = 0.5 * rng.uniform(-options.yaw_jitter_rad, options.yaw_jitter_rad)
        quat = quat_multiply((np.cos(half), np.sin(half), 0.0, 0.0), grasps.pen_quat[row])
        self._write_pen(grasps.pen_pos[row] + rng.uniform(-options.pos_jitter_m, options.pos_jitter_m, 3), quat)
        self._write_drive(self._episode.filtered[0])  # Holds the grasp until the first action.
        mujoco.mj_forward(self.model, data)

    def _write_drive(self, target: np.ndarray) -> None:
        """The motor controller closes its loop on the biased encoder, so it settles at ``target - bias``."""
        drive = target - self._episode.dr.encoder_bias_rad[0]
        self.data.ctrl[self._actuators] = np.clip(drive, hand.JOINT_LOWER, hand.JOINT_UPPER)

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

    def get_state(self) -> blind.BlindPenSpinState:
        """Current state as a batch of one. Body poses must be up to date, contacts are those last solved."""
        data, episode = self.data, self._episode
        joints, speeds = data.qpos[self._joint_qpos], data.qvel[self._joint_dofs]
        pose, speed = data.qpos[self._pen_qpos :][:7], data.qvel[self._pen_dof :][:6]
        rotation = PALM_ROTATION.T @ quat_to_matrix(pose[3:])
        torque = episode.dr.effective_kp * (data.ctrl[self._actuators] - joints[ACTIVE]) - episode.dr.effective_kv * speeds[ACTIVE]
        force, self_collisions = self._contacts()
        wrench = np.concatenate((self.pulses.force_palm, self.pulses.torque_palm), axis=1)
        return blind.BlindPenSpinState(
            joint_pos=joints[None, ACTIVE],
            joint_vel=speeds[None, ACTIVE],
            joint_target=episode.filtered,
            passive_joint_pos=joints[None, PASSIVE],
            fingertip_pos_palm=((data.site_xpos[self._fingertips] - PALM_POSITION) @ PALM_ROTATION)[None],
            fingertip_contact_force=force[None, DISTAL_CONTACT_INDICES],
            pen_pos_palm=((pose[:3] - PALM_POSITION) @ PALM_ROTATION)[None],
            pen_quat_palm=quat_multiply(quat_conjugate(hand.PALM_QUAT_W), pose[3:] / np.linalg.norm(pose[3:]))[None],
            pen_axis_palm=rotation[None, :, 0],
            pen_lin_vel_palm=(speed[:3] @ PALM_ROTATION)[None],
            pen_ang_vel_palm=(rotation @ speed[3:])[None],
            actuator_torque=np.clip(torque, -hand.EFFORT_LIMIT, hand.EFFORT_LIMIT),
            action=episode.action,
            prev_action=episode.prev_action,
            prev_prev_action=episode.prev_prev_action,
            self_collisions=np.array([self_collisions]),
            omega_cmd_palm=self.commands.omega_cmd_palm,
            pen_omega_ema_palm=episode.omega_ema_palm[None].copy(),
            disturbance_wrench_palm=wrench,
            is_vanished=self.vanish.is_vanished.copy(),
            hand_link_contact_force=force[None],
        )

    # --- Gymnasium interface ----------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        spec, rng = self.task_spec, self.np_random
        # A disabled randomization leaves the compiled model alone, whatever its ranges say.
        dr = sample_dr_params(spec.dr if spec.dr.enabled else NOMINAL_DR, 1, rng)
        pen, grasps = spec.pen, self.grasps
        if spec.dr.enabled:
            self._apply_dr(dr)
            pen = replace(pen, length=float(dr.length_m[0]), radius=float(dr.pen_radius_m[0]), mass=float(dr.mass_kg[0]))
        self.commands.reset(rng, initial_cmd=self.fixed_omega_cmd)
        self.vanish.reset()
        self.pulses.reset()
        # A single grasp takes no random number.
        start = int(rng.choice(len(grasps), p=grasps.sample_weights)) if len(grasps) > 1 else 0
        filtered, held = blind.init_blind_action_state(1, grasps.joint_pos[start]), grasps.hold_action[[start]]
        self._episode = episode = _Episode(dr, pen, start, np.zeros(3), filtered, held, held.copy(), held.copy())
        self.reward_terms, self.conditions = {}, {}
        self._write_grasp()
        state = self.get_state()
        episode.pen_axis = state.pen_axis_palm[0]
        self._record(state, first=True)
        return self._observe(), self._metrics(state) | self._reward_fractions()

    def step(self, action):
        episode, spec = self._episode, self.task_spec
        if episode is None or episode.finished:
            raise gym.error.ResetNeeded("Call reset() before step()")
        episode.prev_prev_action, episode.prev_action = episode.prev_action, episode.action
        episode.action = np.clip(np.asarray(action, dtype=np.float64).reshape(1, -1), -1.0, 1.0)
        target, episode.filtered = blind.compute_blind_joint_target(episode.action, episode.filtered, spec.action)
        self._write_drive(target[0])
        mujoco.mj_step(self.model, self.data, spec.timing.decimation)
        mujoco.mj_kinematics(self.model, self.data)  # mj_step leaves body poses one substep behind qpos.
        episode.steps += 1

        state = self.get_state()
        if not self.vanish.is_vanished[0]:
            omega_inst = blind.compute_axis_rotation_vector(
                episode.pen_axis, state.pen_axis_palm[0], spec.timing.control_dt
            )
            alpha = spec.reward.omega_ema_alpha
            episode.omega_ema_palm = (1.0 - alpha) * episode.omega_ema_palm + alpha * omega_inst
            state = replace(state, pen_omega_ema_palm=episode.omega_ema_palm[None].copy())
        # The bridge counted its steps after the previous transition, as in the other backends.
        may_stick = spec.command.cradle_bridge.max_bridge_fail_steps is not None
        spin_stuck = None
        if spec.command.cradle_bridge.max_spin_stall_steps is not None:
            spin_stuck = self.commands.update_spin_stall(
                state.pen_omega_ema_palm, suppressed=self.vanish.suppress_drop_termination
            )
        terminated, truncated, conditions = blind.compute_blind_terminations(
            state, np.array([episode.steps]), spec=spec.termination, timing=spec.timing, suppress_drop=self.vanish,
            bridge_stuck=self.commands.bridge_stuck if may_stick else None, spin_stuck=spin_stuck,
        )
        _, weighted = blind.compute_blind_rewards(
            state, spec=spec.reward, timing=spec.timing, pen=episode.pen, is_vanished=self.vanish.is_vanished,
            bridge=spec.command.cradle_bridge, failed=blind.penalized_failures(conditions),
        )
        self.reward_terms = {name: _finite(value[0]) for name, value in weighted.items()}
        terminated, truncated = bool(terminated[0]), bool(truncated[0])
        self.conditions = {name: bool(value[0]) for name, value in conditions.items()}
        episode.finished = terminated or truncated
        episode.spin_rad += _angle(episode.pen_axis, state.pen_axis_palm[0])
        episode.pen_axis = state.pen_axis_palm[0]
        info = self._metrics(state)
        self._accumulate(info)
        info |= self._reward_fractions()
        if episode.finished:
            info["log"] = self._episode_log(info)
        next_state, encoders, frame = self._advance_events(state)
        self._record(next_state, encoders=encoders, frame=frame)
        if spec.command.cradle_bridge.enabled:
            info["cradle_bridges_completed"] = int(self.commands.bridges_completed[0])
        if may_stick:
            info["bridge_stuck"] = self.conditions["bridge_stuck"]
        if spin_stuck is not None:
            info["spin_stuck"] = self.conditions["spin_stuck"]
        return self._observe(), sum(self.reward_terms.values()), terminated, truncated, info

    def _advance_events(
        self, state: blind.BlindPenSpinState
    ) -> tuple[blind.BlindPenSpinState, tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Move the pen of a vanish event, sample noisy proprioception once, advance commands, return next state."""
        rng, episode = self.np_random, self._episode
        event = self.vanish.step(rng)
        if event.is_vanished[0] or event.reappeared_this_step[0]:
            if event.is_vanished[0]:  # Again in every step, or the pen would fall.
                self._write_pen(np.array(self.vanish.spec.vanish_park_pos_palm), state.pen_quat_palm[0])
            else:
                pose = event.reappear_poses
                self._write_pen(pose.pen_pos_palm[0], pose.pen_quat_palm[0], pose.pen_lin_vel_palm[0], pose.pen_ang_vel_palm[0])
            mujoco.mj_kinematics(self.model, self.data)
            # The contacts last solved belong to the old place.
            state = replace(
                self.get_state(),
                fingertip_contact_force=np.zeros((1, len(hand.FINGERS))),
                hand_link_contact_force=np.zeros((1, hand.NUM_HAND_CONTACT_LINKS)),
            )
            episode.pen_axis = state.pen_axis_palm[0]  # The jump is not a spin.
        _, force, torque = self.pulses.step(rng, suppress_mask=event.is_vanished)
        self.data.xfrc_applied[self._pen_body] = (*(PALM_ROTATION @ force[0]), *(PALM_ROTATION @ torque[0]))
        # Sample noisy/biased proprioception once so the blind Hold gate and actor share the exact same reading.
        noise = self.np_random if self.obs_noise else None
        encoders = blind.sample_blind_encoders(state, dr_params=episode.dr, rng=noise)
        frame = _finite_array(blind.compute_blind_actor_step(state, encoders=encoders, rng=noise))
        if self.fixed_omega_cmd is None or self.commands.bridging[0]:
            bridge = self.commands.spec.cradle_bridge
            stable = blind.is_pen_cradled(state, bridge, frame=frame) if bridge.enabled else None
            self.commands.step(rng, is_cradled=stable)
        next_state = replace(
            state,
            omega_cmd_palm=self.commands.omega_cmd_palm.copy(),
            target_spin_dir=None,
            disturbance_wrench_palm=np.concatenate((force, torque), axis=1),
            is_vanished=event.is_vanished.copy(),
        )
        return next_state, encoders, frame

    # --- Observations -----------------------------------------------------------------------------
    def _record(
        self,
        state: blind.BlindPenSpinState,
        *,
        first: bool = False,
        encoders: tuple[np.ndarray, np.ndarray] | None = None,
        frame: np.ndarray | None = None,
    ) -> None:
        """Store the state of this step. Only here do the history and the observation noise advance."""
        episode, noise = self._episode, self.np_random if self.obs_noise else None
        episode.state = state
        # A diverged state ends the episode, but its observation still reaches the replay buffer.
        if encoders is None:
            encoders = blind.sample_blind_encoders(state, dr_params=episode.dr, rng=noise)
        if frame is None:
            frame = _finite_array(blind.compute_blind_actor_step(state, encoders=encoders, rng=noise))
        if first:
            self.history.reset(initial_frame=frame)
        else:
            self.history.push(frame)
        episode.current_proprio = _finite_array(
            blind.compute_blind_actor_current(state, encoders=encoders, coupling_mode=self.options.coupling_mode)
        )

    def _observe(self) -> dict[str, np.ndarray]:
        """Pure function of what ``_record`` stored. Reading it twice returns the same numbers."""
        episode = self._episode
        actor = np.concatenate((self.history.read_flat(), episode.current_proprio), axis=-1).astype(np.float32)
        critic_terms = blind.compute_blind_critic_terms(
            episode.state,
            dr_params=episode.dr,
            dr_spec=self.task_spec.dr,
            pen=episode.pen,
            is_vanished=episode.state.is_vanished,
        )
        critic = blind.assemble_observation(critic_terms, blind.BLIND_CRITIC_OBSERVATIONS, rng=None)
        return {"actor": _finite_array(actor[0]), "critic": _finite_array(critic[0])}

    # --- Diagnostics ------------------------------------------------------------------------------
    def _metrics(self, state: blind.BlindPenSpinState) -> dict[str, Any]:
        """Tracking of the command in this step. The spin is the path length of the raw pen axis."""
        if state.pen_omega_ema_palm is not None:
            omega = np.asarray(state.pen_omega_ema_palm, dtype=np.float64)
            valid_ang = bool(np.isfinite(omega).all())
        else:
            omega = blind.compute_transverse_ang_vel(state.pen_ang_vel_palm, state.pen_axis_palm)
            ang_vel = np.asarray(state.pen_ang_vel_palm, dtype=np.float64)
            valid_ang = bool(np.isfinite(ang_vel).all() and np.abs(ang_vel).max() <= self.task_spec.termination.max_speed)
        _, axis, _ = blind.decompose_omega_cmd(state.omega_cmd_palm, speed_eps=self.task_spec.reward.cmd_speed_eps_rad_s)
        values = {
            "omega_err_rad_s": np.linalg.norm(omega - state.omega_cmd_palm) if valid_ang else 0.0,
            "spin_rate_along_cmd": np.sum(omega * axis) if valid_ang else 0.0,
            "joint_vel_max_ratio": np.max(np.abs(state.joint_vel) / hand.VELOCITY_LIMIT),
            "pen_spin_rad": self._episode.spin_rad,
        }
        if self.commands.spec.cradle_bridge.enabled:
            values["cradle_bridges_completed"] = self.commands.bridges_completed[0]
        return {name: _finite(value) for name, value in values.items()}

    def _accumulate(self, metrics: dict[str, Any]) -> None:
        episode = self._episode
        for name, value in self.reward_terms.items():
            episode.reward_sums[name] += value
        for name in MEANS:
            episode.metric_sums[name] += metrics[name]
        episode.peak_speed_ratio = max(episode.peak_speed_ratio, metrics["joint_vel_max_ratio"])

    def _reward_fractions(self) -> dict[str, float]:
        """Return so far relative to the ceiling of the steps taken, and of an episode of full length."""
        total = sum(self._episode.reward_sums.values())
        return {
            "reward_frac_of_max": total / (max(self._episode.steps, 1) * self.max_step_reward),
            "episode_return_frac_of_max": total / self.max_possible_return,
            "max_possible_return": self.max_possible_return,
        }

    def _episode_log(self, metrics: dict[str, Any]) -> dict[str, float]:
        """Episode averages under the names that mjlab uses. JAXBL logs ``info["log"]``."""
        episode, duration = self._episode, self.task_spec.timing.episode_length_s
        summary = {name: total / episode.steps for name, total in episode.metric_sums.items()}
        summary |= {"joint_vel_max_ratio": episode.peak_speed_ratio, "episode_steps": float(episode.steps)}
        summary |= {"pen_spin_rad": metrics["pen_spin_rad"]} | self._reward_fractions()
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
            self._renderer = mujoco.Renderer(self.model, self.render_height, self.render_width)
        self._renderer.update_scene(self.data, camera=self.camera_name)
        if self.show_spin_axis and self._episode is not None:
            from ...viz.ghost import add_spin_axis_to_scene

            add_spin_axis_to_scene(self._renderer.scene, self._episode.state.pen_pos_palm[0], self.omega_cmd_palm)
        return self._renderer.render()

    @contextmanager
    def evaluation_context(self) -> Iterator[None]:
        """Let JAXBL evaluate on this environment and then continue the interrupted episode."""
        names = (
            "_episode", "commands", "fixed_omega_cmd", "vanish", "pulses", "history", "_np_random", "_np_random_seed",
            "reward_terms", "conditions",
        )  # fmt: skip
        saved, state = copy.deepcopy({name: getattr(self, name) for name in names}), copy.copy(self.data)
        try:
            yield
        finally:
            for name, value in saved.items():
                setattr(self, name, value)
            if self.task_spec.dr.enabled and self._episode is not None:
                self._apply_dr(self._episode.dr)
            mujoco.mj_copyData(self.data, self.model, state)

    def close(self) -> None:
        """Release the renderer. The environment stays usable, and ``render`` creates a new one."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def _finite_array(value: np.ndarray) -> np.ndarray:
    return np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


__all__ = ["AllexReactiveGymEnv"]
