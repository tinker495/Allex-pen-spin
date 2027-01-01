"""Small, explicit fixtures. Simulator and learner setup belongs to the tests using it."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

# The command-line scripts are importable directly, including their sibling imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.fixture
def gpu_enabled():
    if os.environ.get("ALLEX_RUN_GPU") != "1":
        pytest.skip("GPU execution requires ALLEX_RUN_GPU=1")
    return True


@pytest.fixture(scope="session")
def library():
    from allex_pen_spin.backends.gym_env import MULTI_AXIS_OPTIONS
    from allex_pen_spin.backends.gym_env.resources import load_library

    return load_library("multi_axis", clip_dir=MULTI_AXIS_OPTIONS["clip_dir"])


@pytest.fixture
def blind_state():
    """A supported pen rotating about the palm normal, with unloaded motors."""
    from allex_pen_spin.core import allex_hand as hand
    from allex_pen_spin.core.blind_spec import BlindPenSpinState

    def make(count=1):
        q = np.tile(hand.DEFAULT_JOINT_POS, (count, 1))
        pos = np.tile(hand.READY_PEN_POS_PALM, (count, 1))
        return BlindPenSpinState(
            joint_pos=q,
            joint_vel=np.zeros_like(q),
            joint_target=q.copy(),
            passive_joint_pos=hand.eval_coupled_joints(q),
            fingertip_pos_palm=np.repeat(pos[:, None], 5, axis=1),
            fingertip_contact_force=np.ones((count, 5)),
            pen_pos_palm=pos,
            pen_quat_palm=np.tile(hand.READY_PEN_QUAT_PALM, (count, 1)),
            pen_axis_palm=np.tile([0., 0., 1.], (count, 1)),
            pen_lin_vel_palm=np.zeros_like(pos),
            pen_ang_vel_palm=np.tile([3., 0., 0.], (count, 1)),
            omega_cmd_palm=np.tile([3., 0., 0.], (count, 1)),
            actuator_torque=np.zeros_like(q),
            action=np.zeros_like(q),
            prev_action=np.zeros_like(q),
            prev_prev_action=np.zeros_like(q),
            self_collisions=np.zeros(count),
        )

    return make
