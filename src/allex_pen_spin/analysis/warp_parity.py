"""Compare the generated MJCF assets in CPU MuJoCo and MuJoCo Warp.

Run with an interpreter that has ``mujoco_warp``. Prints one JSON document per run::

    python -m allex_pen_spin.analysis.warp_parity [asset.xml ...]

The robot-only sweep makes fingers collide. Trajectories of the two simulators may part there, so it also
runs without contacts, where both must agree to float precision.
"""

from __future__ import annotations

import json
import sys

import mujoco
import numpy as np

from .. import paths
from ..core import allex_hand as hand


def _coupling_mode(model: mujoco.MjModel) -> str:
    return min(hand.COUPLING_POLYCOEF, key=lambda mode: np.abs(model.eq_data[:5, :5] - hand.COUPLING_POLYCOEF[mode]).max())


def _coupling_residual(qpos: np.ndarray, mode: str) -> float:
    joints = np.asarray(qpos, dtype=np.float64)[..., : hand.NUM_JOINTS]
    expected = hand.eval_coupled_joints(joints[..., hand.ACTIVE_IN_FULL], mode)
    return float(np.abs(joints[..., hand.PASSIVE_IN_FULL] - expected).max())


def compare(path: str, *, contacts: bool = True, steps: int = 200, worlds: int = 4) -> dict:
    """Step both simulators with the same smooth joint targets and compare their hand states."""
    import mujoco_warp as mjw
    import warp as wp

    model = mujoco.MjModel.from_xml_path(path)
    if not contacts:
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    mode = _coupling_mode(model)
    data = mujoco.MjData(model)
    has_pen = model.nkey > 0
    if has_pen:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    else:
        data.qpos[:] = hand.expand_joints(hand.DEFAULT_JOINT_POS, mode)
    warp_model = mjw.put_model(model)
    warp_data = mjw.put_data(model, data, nworld=worlds, nconmax=128, njmax=1024)

    base, amplitude = hand.DEFAULT_JOINT_POS, 0.25 * (hand.JOINT_UPPER - hand.JOINT_LOWER)
    residual = {"cpu": 0.0, "gpu": 0.0}
    hand_difference = coupling_difference = 0.0
    finite = True
    for step in range(steps):
        # The pen scene keeps its grasp. The free hand sweeps its joints through half of their range.
        phase = 0.0 if has_pen else np.sin(2 * np.pi * step / steps)
        target = np.clip(base + phase * amplitude, hand.JOINT_LOWER, hand.JOINT_UPPER)
        data.ctrl[:] = target
        warp_data.ctrl.assign(np.tile(target, (worlds, 1)).astype(np.float32))
        mujoco.mj_step(model, data)
        mjw.step(warp_model, warp_data)
        if step % 10 == 9 or step == steps - 1:
            qpos, qvel = warp_data.qpos.numpy(), warp_data.qvel.numpy()
            finite &= bool(np.isfinite(qpos).all() and np.isfinite(qvel).all() and np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
            residual["cpu"] = max(residual["cpu"], _coupling_residual(data.qpos, mode))
            residual["gpu"] = max(residual["gpu"], _coupling_residual(qpos, mode))
            difference = np.abs(qpos[:, : hand.NUM_JOINTS] - data.qpos[: hand.NUM_JOINTS])
            hand_difference = max(hand_difference, float(difference.max()))
            coupling_difference = max(coupling_difference, float(difference[:, hand.PASSIVE_IN_FULL].max()))
    result = {
        "asset": path,
        "device": str(wp.get_device()),
        "coupling_mode": mode,
        "contacts": contacts,
        "steps": steps,
        "worlds": worlds,
        "finite": finite,
        "coupling_residual_rad": residual,
        "max_hand_qpos_difference_rad": hand_difference,
        "max_passive_qpos_difference_rad": coupling_difference,
    }
    if has_pen:
        result["pen_position_difference_mm"] = float(1e3 * np.abs(warp_data.qpos.numpy()[:, 20:23] - data.qpos[20:23]).max())
        result["pen_drop_mm"] = float(1e3 * (model.key_qpos[0, 22] - warp_data.qpos.numpy()[:, 22].min()))
    return result


def main() -> None:
    assets = sys.argv[1:] or [str(paths.HAND_MJCF), str(paths.PEN_SCENE_MJCF)]
    results = [compare(path) for path in assets]
    results += [compare(row["asset"], contacts=False) for row in results if "pen_drop_mm" not in row]
    print(json.dumps(results))


if __name__ == "__main__":
    main()
