"""Measure the right hand of the upstream ``ALLEX.xml`` in MuJoCo.

Every probe runs on the unmodified upstream geometry and joint parameters. Only one finger joint moves
at a time. The other active joints and the arm are held by a very large armature, while the coupled
distal joint stays free, so its inertia is part of the measurement. Gravity is oriented as in the
palm-up mount.
"""

from __future__ import annotations

import copy
import json
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np

from .. import paths
from ..assets.builder import build_hand_mjcf
from ..core import allex_hand as hand
from ..core.motion import PenSpinMotionLibrary
from .report import render_report

BREAKAWAY_SPEED = 0.01  # rad/s
BREAKAWAY_HOLD_S = 0.4
SLIP_SPEED_GAIN = 0.002  # rad/s gained over the second half of the hold
SLIP_TRAVEL = 0.1  # rad
DEX5S_PEAK_SPEED = 7.02  # rad/s, README of unitree_dex5s_pen_spin
_LOCKED_ARMATURE = 1e6
_ARM_JOINTS = (
    "R_Shoulder_Pitch_Joint", "R_Shoulder_Roll_Joint", "R_Shoulder_Yaw_Joint", "R_Elbow_Joint",
    "R_Wrist_Yaw_Joint", "R_Wrist_Roll_Joint", "R_Wrist_Pitch_Joint",
)  # fmt: skip


@dataclass(frozen=True)
class Drive:
    """Actuator state during a probe. ``scale`` multiplies both kp and kv."""

    name: str
    scale: float

    def apply(self, model: mujoco.MjModel, actuator: int) -> None:
        model.actuator_gainprm[:, 0] = 0
        model.actuator_biasprm[:, :3] = 0
        joint = model.actuator_trnid[actuator, 0]
        index = hand.ACTIVE_JOINT_NAMES.index(model.joint(joint).name)
        kp, kv = hand.KP[index] * self.scale, hand.KV[index] * self.scale
        model.actuator_gainprm[actuator, 0] = kp
        model.actuator_biasprm[actuator, 1:3] = -kp, -kv


DISABLED = Drive("actuator_disabled", 0.0)
NOMINAL_PD = Drive("pd_nominal", 1.0)
COMPLIANT_PD = Drive("pd_compliant_0.1x", 0.1)


@lru_cache(maxsize=1)
def _compiled_upstream() -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(paths.ALLEX_MJCF))


def upstream_model() -> mujoco.MjModel:
    """A private copy of the upstream model. Compiling its meshes takes far longer than copying it."""
    return copy.copy(_compiled_upstream())


class JointProbe:
    """Upstream model with a single right-hand active joint free to move."""

    def __init__(self, name: str, *, gravity: bool):
        self.model = upstream_model()
        self.data = mujoco.MjData(self.model)
        self.index = hand.ACTIVE_JOINT_NAMES.index(name)
        self.actuator = self.model.actuator(hand.ACTUATOR_NAMES[self.index]).id
        self.dof = self.model.joint(name).dofadr[0]
        finger = self.index // 3
        self.moves_distal = self.index in hand.COUPLING_PARENT
        self.distal_dof = self.model.joint(hand.PASSIVE_JOINT_NAMES[finger]).dofadr[0]
        free = {self.dof, self.distal_dof}
        for dof in range(self.model.nv):
            if dof not in free:
                self.model.dof_armature[dof] = _LOCKED_ARMATURE
        # The default tolerance scales with the inertia of the locked joints and would stop the solver
        # before the finger friction has converged.
        self.model.opt.tolerance = 0.0
        self.model.opt.ls_tolerance = 1e-6
        # Contacts are not part of a joint property.
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        mujoco.mj_kinematics(self.model, self.data)
        palm = self.data.body(hand.PALM_LINK_NAME).xmat.reshape(3, 3)
        up = palm @ hand.palm_rotation_w().T @ np.array((0.0, 0.0, 1.0))
        self.model.opt.gravity[:] = -9.81 * up if gravity else 0.0
        self.mid = 0.5 * (hand.JOINT_LOWER + hand.JOINT_UPPER)

    def reset(self, angle: float, drive: Drive) -> None:
        mujoco.mj_resetData(self.model, self.data)
        drive.apply(self.model, self.actuator)
        active = self.mid.copy()
        active[self.index] = angle
        for name, value in zip(hand.JOINT_NAMES, hand.expand_joints(active), strict=True):
            self.data.qpos[self.model.joint(name).qposadr[0]] = value
        self.data.ctrl[self.actuator] = angle
        mujoco.mj_forward(self.model, self.data)

    def _moves(self, torque: float, drive: Drive, *, slip: bool) -> bool:
        """Whether a constant torque exceeds the speed threshold or, with ``slip``, keeps accelerating."""
        self.reset(self.mid[self.index], drive)
        self.data.qfrc_applied[self.dof] = torque
        steps = round(BREAKAWAY_HOLD_S / self.model.opt.timestep)
        halfway = travel = 0.0
        for step in range(steps):
            mujoco.mj_step(self.model, self.data)
            speed = float(np.sign(torque) * self.data.qvel[self.dof])
            travel += speed * self.model.opt.timestep
            # Creep below the friction limit covers at most a few hundredths of a radian.
            if (travel > SLIP_TRAVEL) if slip else (speed > BREAKAWAY_SPEED):
                return True
            if step == steps // 2:
                halfway = speed
        return slip and speed - halfway > SLIP_SPEED_GAIN

    def breakaway(self, direction: int, drive: Drive, *, slip: bool = False) -> float:
        """Smallest torque magnitude in ``direction`` that moves the joint."""
        low, high = 0.0, 3 * hand.FRICTIONLOSS[self.index] + 0.05
        if not self._moves(direction * high, drive, slip=slip):
            raise RuntimeError(f"No breakaway below {high} N m")
        for _ in range(11):
            middle = 0.5 * (low + high)
            if self._moves(direction * middle, drive, slip=slip):
                high = middle
            else:
                low = middle
        return float(high)

    def gravity_torque(self) -> float:
        self.reset(self.mid[self.index], DISABLED)
        torque = self.data.qfrc_bias[self.dof]
        if self.moves_distal:
            gradient = hand.coupled_joint_gradient(self.mid)[self.index // 3]
            torque += gradient * self.data.qfrc_bias[self.distal_dof]
        return float(torque)

    def analytic_inertia(self) -> float:
        """Joint-space inertia including armature and the distal link reflected through the coupling."""
        self.reset(self.mid[self.index], DISABLED)
        inertia = np.zeros((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, inertia)
        direction = np.zeros(self.model.nv)
        direction[self.dof] = 1.0
        if self.moves_distal:
            direction[self.distal_dof] = hand.coupled_joint_gradient(self.mid)[self.index // 3]
        return float(direction @ inertia @ direction)

    def measured_inertia(self) -> float:
        """Torque difference over acceleration difference, which cancels the constant dry friction."""
        friction = hand.FRICTIONLOSS[self.index]
        torques = np.array((3.0, 9.0)) * friction
        acceleration = []
        for torque in torques:
            self.reset(self.mid[self.index], DISABLED)
            self.data.qfrc_applied[self.dof] = torque
            speeds = []
            for _ in range(15):
                mujoco.mj_step(self.model, self.data)
                speeds.append(self.data.qvel[self.dof])
            times = self.model.opt.timestep * np.arange(1, 16)
            acceleration.append(np.polyfit(times[5:], speeds[5:], 1)[0])
        return float(np.diff(torques)[0] / np.diff(acceleration)[0])

    def step_response(self, start: float, target: float) -> dict[str, float]:
        self.reset(start, NOMINAL_PD)
        self.data.ctrl[self.actuator] = target
        dt = self.model.opt.timestep
        position, speed, torque = [], [], []
        for _ in range(round(1.0 / dt)):
            mujoco.mj_step(self.model, self.data)
            position.append(self.data.qpos[self.model.joint(hand.ACTIVE_JOINT_NAMES[self.index]).qposadr[0]])
            speed.append(self.data.qvel[self.dof])
            torque.append(self.data.qfrc_actuator[self.dof])
        progress = (np.array(position) - start) / (target - start)
        speed = np.sign(target - start) * np.array(speed)
        rise = [int(np.argmax(progress >= level)) for level in (0.1, 0.9)]
        required = np.flatnonzero(speed >= DEX5S_PEAK_SPEED)
        return {
            "amplitude_rad": abs(target - start),
            "peak_speed_rad_s": float(speed.max()),
            "peak_torque_nm": float(np.abs(torque).max()),
            "rise_time_10_90_ms": 1e3 * dt * (rise[1] - rise[0]) if progress.max() >= 0.9 else None,
            "overshoot_pct": 100 * max(0.0, float(progress.max()) - 1),
            "time_to_7.02_rad_s_ms": 1e3 * dt * (int(required[0]) + 1) if len(required) else None,
            "final_error_deg": float(np.degrees(abs(position[-1] - target))),
        }


# --- Audits ---------------------------------------------------------------------------------------
def _urdf_limits() -> dict[str, dict[str, float]]:
    root = ET.parse(paths.ALLEX_URDF).getroot()
    return {
        joint.get("name"): {key: float(value) for key, value in joint.find("limit").attrib.items()}
        for joint in root.findall("joint")
        if joint.find("limit") is not None
    }


def audit_parameters() -> dict:
    model = upstream_model()
    urdf = _urdf_limits()
    actuators = {model.joint(model.actuator_trnid[a, 0]).name: a for a in range(model.nu)}
    joints = {}
    for name in (*_ARM_JOINTS, *hand.JOINT_NAMES):
        joint = model.joint(name)
        dof = joint.dofadr[0]
        limited = bool(joint.limited[0])
        row = {
            "range_rad": joint.range.tolist() if limited else None,
            "armature_kg_m2": float(model.dof_armature[dof]),
            "frictionloss_nm": float(model.dof_frictionloss[dof]),
            "damping_nms_rad": float(model.dof_damping[dof]),
            "actuatorfrcrange_nm": model.jnt_actfrcrange[joint.id].tolist() if model.jnt_actfrclimited[joint.id] else None,
            "actuatorgravcomp": bool(model.jnt_actgravcomp[joint.id]),
            "urdf_velocity_limit_rad_s": urdf[name]["velocity"],
            "urdf_effort_limit_nm": urdf[name]["effort"],
            "kp": None,
            "kv": None,
        }
        if name in actuators:
            row["kp"] = float(model.actuator_gainprm[actuators[name], 0])
            row["kv"] = float(-model.actuator_biasprm[actuators[name], 2])
        joints[name] = row

    root = model.body("R_Elbow_Link").id
    bodies = {}
    for body in range(root, model.nbody):
        name, ancestor = model.body(body).name, body
        while ancestor > root:
            ancestor = model.body_parentid[ancestor]
        if ancestor == root:
            bodies[name] = {
                "mass_kg": float(model.body_mass[body]),
                "diag_inertia_kg_m2": model.body_inertia[body].tolist(),
                "com_m": model.body_ipos[body].tolist(),
            }
    couplings = {}
    for equality in range(model.neq):
        name = model.equality(equality).name
        if name.startswith("eq_r_"):
            couplings[name] = {
                "passive": model.joint(model.eq_obj1id[equality]).name,
                "parent": model.joint(model.eq_obj2id[equality]).name,
                "polycoef": model.eq_data[equality, :5].tolist(),
            }
    finger_mass = sum(b["mass_kg"] for n, b in bodies.items() if any(f in n for f in hand.FINGERS))
    return {
        "joints": joints,
        "bodies": bodies,
        "couplings": couplings,
        "total_finger_mass_kg": finger_mass,
        "bodies_with_gravcomp": int(np.count_nonzero(model.body_gravcomp)),
        "joints_with_actuatorgravcomp": int(np.count_nonzero(model.jnt_actgravcomp)),
    }


def probe_joint(name: str) -> dict:
    probe, loaded = JointProbe(name, gravity=False), JointProbe(name, gravity=True)
    index = probe.index
    friction, effort = float(hand.FRICTIONLOSS[index]), float(hand.EFFORT_LIMIT[index])
    breakaway = {drive.name: max(probe.breakaway(sign, drive) for sign in (1, -1)) for drive in (DISABLED, NOMINAL_PD, COMPLIANT_PD)}
    gravity = {f"{'+' if sign > 0 else '-'}": loaded.breakaway(sign, DISABLED) for sign in (1, -1)}
    low, high = float(hand.JOINT_LOWER[index]), float(hand.JOINT_UPPER[index])
    middle = 0.5 * (low + high)
    full = [probe.step_response(a, b) for a, b in ((low, high), (high, low))]
    small = [probe.step_response(middle - s * 0.25, middle + s * 0.25) for s in (1, -1)]

    def slower(rows):
        return min(rows, key=lambda row: row["peak_speed_rad_s"])

    slip = max(probe.breakaway(sign, DISABLED, slip=True) for sign in (1, -1))
    return {
        "breakaway_nm": breakaway,
        "slip_torque_nm": slip,
        "breakaway_disabled_palm_up_gravity_nm": gravity,
        "gravity_torque_mid_rom_nm": loaded.gravity_torque(),
        "slip_pct_of_peak_torque": 100 * slip / effort,
        "torque_to_deflect_5deg_pd_nominal_nm": friction + float(hand.KP[index]) * np.radians(5),
        "torque_to_deflect_5deg_pd_compliant_nm": friction + 0.1 * float(hand.KP[index]) * np.radians(5),
        "inertia_analytic_kg_m2": probe.analytic_inertia(),
        "inertia_measured_kg_m2": probe.measured_inertia(),
        "step_full_range": slower(full),
        "step_0.5_rad": slower(small),
        "urdf_velocity_limit_rad_s": float(hand.VELOCITY_LIMIT[index]),
    }


def probe_coupling(samples: int = 2001) -> dict:
    """Compare quartic and linear distal angles over the full range of each driving joint."""
    model = upstream_model()
    data = mujoco.MjData(model)
    address = [model.joint(name).qposadr[0] for name in hand.JOINT_NAMES]
    result = {}
    for finger, parent in enumerate(hand.COUPLING_PARENT):
        sweep = np.linspace(hand.JOINT_LOWER[parent], hand.JOINT_UPPER[parent], samples)
        active = np.zeros((samples, hand.NUM_ACTIVE))
        active[:, parent] = sweep
        angle = {mode: hand.eval_coupled_joints(active, mode)[:, finger] for mode in hand.COUPLING_POLYCOEF}
        tips = {}
        for mode in hand.COUPLING_POLYCOEF:
            tips[mode] = np.empty((samples, 3))
            for row, full in enumerate(hand.expand_joints(active, mode)):
                data.qpos[address] = full
                mujoco.mj_kinematics(model, data)
                tips[mode][row] = data.body(hand.FINGERTIP_NAMES[finger]).xpos
        error = np.degrees(angle["linear"] - angle["quartic"])
        distance = 1e3 * np.linalg.norm(tips["linear"] - tips["quartic"], axis=1)
        worst, farthest = int(np.argmax(np.abs(error))), int(np.argmax(distance))
        result[hand.FINGERS[finger]] = {
            "parent_joint": hand.ACTIVE_JOINT_NAMES[parent],
            "max_angle_error_deg": float(abs(error[worst])),
            "signed_error_at_max_deg": float(error[worst]),
            "parent_at_max_angle_error_rad": float(sweep[worst]),
            "rms_angle_error_deg": float(np.sqrt(np.mean(error**2))),
            "max_fingertip_error_mm": float(distance[farthest]),
            "parent_at_max_fingertip_error_rad": float(sweep[farthest]),
            "rms_fingertip_error_mm": float(np.sqrt(np.mean(distance**2))),
            "quartic_monotonic": bool(np.all(np.diff(angle["quartic"]) > 0)),
        }
    return result


def coupling_violation(model: mujoco.MjModel, force: float, *, settle_s: float = 1.0) -> dict[str, float]:
    """Distal angle error of each finger while ``force`` newtons press on its fingertip pad."""
    model = copy.copy(model)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    model.opt.gravity[:] = 0.0
    data = mujoco.MjData(model)
    active = hand.DEFAULT_JOINT_POS.copy()
    active[list(hand.COUPLING_PARENT)] = 0.8
    address = [model.joint(name).qposadr[0] for name in hand.JOINT_NAMES]
    data.qpos[address] = hand.expand_joints(active)
    data.ctrl[[model.actuator(name).id for name in hand.ACTUATOR_NAMES]] = active
    for _ in range(round(settle_s / model.opt.timestep)):
        mujoco.mj_kinematics(model, data)
        for finger, tip in zip(hand.FINGERS, hand.FINGERTIP_NAMES, strict=True):
            normal = (0.0, 0.0, 1.0) if finger == "Thumb" else (-1.0, 0.0, 0.0)  # Into the pad.
            rotation = data.body(f"R_{finger}_Distal_Link").xmat.reshape(3, 3)
            data.xfrc_applied[model.body(tip).id, :3] = force * rotation @ normal
        mujoco.mj_step(model, data)
    joints = data.qpos[address]
    error = joints[list(hand.PASSIVE_IN_FULL)] - hand.eval_coupled_joints(joints[list(hand.ACTIVE_IN_FULL)])
    return dict(zip(hand.FINGERS, np.degrees(np.abs(error)).tolist(), strict=True))


def dex5s_reference() -> dict:
    """Identified Dex5s drives and the joint speeds of its reference clips."""
    rows = [row["fitted"] for row in json.loads(paths.DEX5S_SYSID.read_text())["joints"]]
    speeds = []
    for path in sorted(paths.DEX5S_CLIP_DIR.glob("clip_*.npz")):
        with np.load(path, allow_pickle=False) as clip:
            speeds.append(np.abs(np.diff(clip["reference_qpos"].astype(np.float64), axis=0)).ravel() * 50)
    speeds = np.concatenate(speeds)

    def spread(key):
        values = [row[key] for row in rows]
        return {"min": min(values), "median": float(np.median(values)), "max": max(values)}

    return {
        "policy_peak_joint_speed_rad_s": DEX5S_PEAK_SPEED,
        "reference_clip_speed_rad_s": {"p99": float(np.quantile(speeds, 0.99)), "max": float(speeds.max())},
        "static_friction_nm": spread("friction"),
        "armature_kg_m2": spread("armature"),
        "effort_limit_nm": spread("effort_limit"),
        "stiffness_nm_rad": spread("stiffness"),
    }


def reference_clip_speeds() -> dict | None:
    """Peak joint speeds of the retargeted clips, if they have been generated."""
    if not (paths.CLIP_DIR / "index.json").is_file():
        return None
    speed = np.abs(PenSpinMotionLibrary.load(paths.CLIP_DIR).arrays["joint_vel"]).max(axis=0)
    return {
        "max_speed_rad_s": dict(zip(hand.ACTIVE_JOINT_NAMES, speed.tolist(), strict=True)),
        "max_fraction_of_limit": float((speed / hand.VELOCITY_LIMIT).max()),
    }


def run(workers: int | None = None) -> dict:
    """Run every audit and probe. Joints are independent, so they are measured in parallel."""
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    _compiled_upstream()  # Inherited by the forked workers.
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        probes = dict(zip(hand.ACTIVE_JOINT_NAMES, pool.map(probe_joint, hand.ACTIVE_JOINT_NAMES), strict=True))
    return {
        "schema": "allex_dissection:1",
        "source": "third_party/allex_model/mjcf/ALLEX.xml",
        "mujoco": mujoco.__version__,
        "breakaway_speed_rad_s": BREAKAWAY_SPEED,
        "breakaway_hold_s": BREAKAWAY_HOLD_S,
        "audit": audit_parameters(),
        "probes": probes,
        "coupling": probe_coupling(),
        "coupling_violation_deg_at_1N": {
            "upstream": coupling_violation(_compiled_upstream(), 1.0),
            "generated": coupling_violation(mujoco.MjModel.from_xml_path(str(build_hand_mjcf())), 1.0),
        },
        "dex5s": dex5s_reference(),
        "reference_clips": reference_clip_speeds(),
    }


# --- Report ---------------------------------------------------------------------------------------
def write_report(result: dict, markdown: Path, machine: Path) -> None:
    machine.parent.mkdir(parents=True, exist_ok=True)
    machine.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    markdown.write_text(render_report(result), encoding="utf-8")
