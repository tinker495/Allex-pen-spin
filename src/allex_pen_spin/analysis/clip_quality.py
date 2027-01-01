"""Measure retargeted clips, both kinematically and by open-loop replay in MuJoCo."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from .. import paths
from ..core import allex_hand as hand
from ..core.motion import PenSpinClip
from ..core.pen import PEN_GEOM_NAME, PEN_JOINT_NAME
from ..core.retarget import HandPenModel, HumanClip, Targets, nearest_to_pen
from ..core.rotations import finite_difference, normalize, quat_multiply, quat_to_matrix
from ..core.task_spec import DEFAULT_TASK, pen_axis_error

TOUCH_M = 0.001
CONTACT_MATCH_M = 0.002


def kinematic_quality(clip: PenSpinClip, human: HumanClip, targets: Targets, model: HandPenModel) -> dict:
    """Compare a clip with its source and measure penetration, contact and speed."""
    pen_rot = quat_to_matrix(clip.pen_quat_palm)
    link_distance = np.full((clip.num_frames, 15), 0.03)
    penetration = np.zeros(clip.num_frames)
    overlap = np.zeros(clip.num_frames)
    chains = np.empty((clip.num_frames, 5, 4, 3))
    for frame in range(clip.num_frames):
        model.set_state(clip.joint_pos[frame].astype(np.float64), clip.pen_pos_palm[frame], pen_rot[frame])
        for finger, points in enumerate(model.chain_points()):
            chains[frame, finger] = [model.to_palm(point) for _, point in points]
        for geom, distance, _, _ in model.pen_distances(0.03):
            penetration[frame] = max(penetration[frame], -distance)
            link = model.geom_link.get(geom)
            if link is not None:
                link_distance[frame, link] = min(link_distance[frame, link], distance)
        overlap[frame] = max((-depth for depth, _ in model.self_penetrations()), default=0.0)
    directions = normalize(np.diff(chains, axis=2))
    direction_error = np.degrees(np.arccos(np.clip(np.sum(directions * targets.directions, axis=-1), -1, 1)))

    touching = (link_distance < TOUCH_M).sum(axis=1)
    wanted = targets.contact >= 1
    axis = pen_rot[..., 0]
    _, along, offset = nearest_to_pen(chains, clip.pen_pos_palm.astype(np.float64), axis, model.pen_half)
    # Recorded offsets below the ambiguity threshold have no reliable side.
    clear = wanted & (targets.offset_weight >= 1)
    same_side = np.sum(offset * targets.offset, axis=-1) > 0
    slide = 1e3 * np.abs(along - targets.along)[wanted]
    source_axis = human.pen_rot[..., 0]
    shift = 1e3 * np.linalg.norm(clip.pen_pos_palm - human.pen_pos, axis=1)
    tilt = np.degrees(pen_axis_error(axis, source_axis))
    travel = np.degrees(np.linalg.norm(np.diff(axis, axis=0), axis=1)).sum()
    speed = np.abs(clip.joint_vel)
    acceleration = np.abs(finite_difference(clip.joint_vel, clip.dt))[:-2]
    return {
        "frames": clip.num_frames,
        "duration_s": clip.num_frames * clip.dt,
        "phalanx_direction_error_deg": {"mean": float(direction_error.mean()), "p95": float(np.quantile(direction_error, 0.95))},
        "pen_correction_mm": {"mean": float(shift.mean()), "max": float(shift.max())},
        "pen_axis_correction_deg": {"mean": float(tilt.mean()), "max": float(tilt.max())},
        "pen_penetration_mm": {"p99": float(1e3 * np.quantile(penetration, 0.99)), "max": float(1e3 * penetration.max())},
        "hand_self_penetration_mm": {"p99": float(1e3 * np.quantile(overlap, 0.99)), "max": float(1e3 * overlap.max())},
        "human_contacts_reproduced": float((link_distance[wanted] < CONTACT_MATCH_M).mean()),
        "contact_side_agreement": float(same_side[clear].mean()),
        "contact_side_agreement_by_finger": {
            finger: float(same_side[:, 3 * i : 3 * i + 3][clear[:, 3 * i : 3 * i + 3]].mean()) for i, finger in enumerate(hand.FINGERS)
        },
        "contact_shift_along_pen_mm": {"median": float(np.median(slide)), "p90": float(np.quantile(slide, 0.9))},
        "frames_with_contact": float((touching >= 1).mean()),
        "frames_with_two_or_more_links": float((touching >= 2).mean()),
        "pen_axis_travel_rev": float(travel / 360),
        "pen_peak_speed_rad_s": float(np.linalg.norm(clip.pen_ang_vel_palm, axis=1).max()),
        "joint_speed_rad_s": {"p99": float(np.quantile(speed, 0.99)), "max": float(speed.max())},
        "joint_speed_max_fraction_of_limit": float((speed / hand.VELOCITY_LIMIT).max()),
        "joint_acceleration_max_rad_s2": float(acceleration.max()),
        "linear_coupling_fingertip_error_mm": float(1e3 * np.linalg.norm(clip.fingertip_pos_palm - clip.fingertip_pos_palm_linear, axis=-1).max()),
    }


def set_clip_state(model: mujoco.MjModel, data: mujoco.MjData, clip: PenSpinClip, frame: int) -> None:
    """Write the reference state of one frame, including velocities, into a hand-pen scene."""
    rotation, joints = hand.palm_rotation_w(), clip.joint_pos[frame].astype(np.float64)
    data.qpos[: hand.NUM_JOINTS] = hand.expand_joints(joints)
    velocity = clip.joint_vel[frame].astype(np.float64)
    data.qvel[list(hand.ACTIVE_IN_FULL)] = velocity
    data.qvel[list(hand.PASSIVE_IN_FULL)] = hand.coupled_joint_gradient(joints) * velocity[list(hand.COUPLING_PARENT)]
    joint = model.joint(PEN_JOINT_NAME)
    position, speed = joint.qposadr[0], joint.dofadr[0]
    data.qpos[position : position + 3] = np.asarray(hand.PALM_POS_W) + rotation @ clip.pen_pos_palm[frame]
    data.qpos[position + 3 : position + 7] = quat_multiply(hand.PALM_QUAT_W, clip.pen_quat_palm[frame])
    data.qvel[speed : speed + 3] = rotation @ clip.pen_lin_vel_palm[frame]
    # A free joint stores the angular velocity in the body frame.
    data.qvel[speed + 3 : speed + 6] = quat_to_matrix(clip.pen_quat_palm[frame]).T @ clip.pen_ang_vel_palm[frame]
    data.ctrl[:] = joints


def open_loop_replay(clip: PenSpinClip, scene: Path = paths.PEN_SCENE_MJCF, *, stride: int = 25, horizon_s: float = 2.0) -> dict:
    """Track the joint reference with the nominal PD drives and count steps until the pen is lost."""
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    limits, timing = DEFAULT_TASK.termination, DEFAULT_TASK.timing
    rotation, origin = hand.palm_rotation_w(), np.asarray(hand.PALM_POS_W)
    axes = quat_to_matrix(clip.pen_quat_palm)[..., 0]
    pen = model.geom(PEN_GEOM_NAME).bodyid[0]
    active = list(hand.ACTIVE_IN_FULL)
    horizon = round(horizon_s / timing.control_dt)
    survival, joint_error, power, load = [], [], [], []
    for start in range(0, clip.num_frames - horizon, stride):
        mujoco.mj_resetData(model, data)
        set_clip_state(model, data, clip, start)
        lasted = horizon
        for step in range(1, horizon + 1):
            data.ctrl[:] = clip.joint_pos[start + step]
            mujoco.mj_step(model, data, timing.decimation)
            position = rotation.T @ (data.xpos[pen] - origin)
            axis = rotation.T @ data.xmat[pen].reshape(3, 3)[:, 0]
            joint_error.append(np.abs(data.qpos[active] - clip.joint_pos[start + step]))
            torque = data.qfrc_actuator[active]
            power.append(np.abs(torque * data.qvel[active]).sum())
            load.append(np.square(torque / hand.EFFORT_LIMIT).sum())
            lost = np.linalg.norm(position - clip.pen_pos_palm[start + step]) > limits.pen_pos_err_m
            if lost or pen_axis_error(axis, axes[start + step]) >= limits.pen_axis_err_rad:
                lasted = step
                break
        survival.append(lasted * timing.control_dt)
    survival = np.array(survival)
    return {
        "starts": len(survival),
        "horizon_s": horizon_s,
        "median_survival_s": float(np.median(survival)),
        "mean_survival_s": float(survival.mean()),
        "survived_horizon": float((survival >= horizon_s - 1e-9).mean()),
        "joint_tracking_error_deg": {"mean": float(np.degrees(np.mean(joint_error))), "p99": float(np.degrees(np.quantile(joint_error, 0.99)))},
        "mean_mechanical_power_w": float(np.mean(power)),
        "mean_normalized_torque_sq": float(np.mean(load)),
    }
