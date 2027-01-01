"""A reversal passes through a stable, observable Hold before spinning again."""

import shutil
from dataclasses import replace

import numpy as np
import pytest

from allex_pen_spin import paths
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import blind_spec as blind
from allex_pen_spin.core import cradle_hub as hub

HUB_DIR = paths.REPO_ROOT / "data/allex_pen_spin_augmented/cradle_hub_synth"
HUB = hub.PALM_CRADLE_HUB_CLIP
CCW, CW, HOLD = (2., 0., 0.), (-2., 0., 0.), (0., 0., 0.)
COMMAND = blind.PALM_CRADLE_HUB_CMD
GATE = COMMAND.cradle_bridge
PAIR = ("synth_palm_spin_ccw_fast_u", "synth_palm_spin_cw")


@pytest.fixture(scope="module")
def manifest():
    return hub.CradleHubManifest.load(HUB_DIR)


def test_synthetic_manifest_is_a_bidirectional_star(manifest):
    spokes = set(hub.PALM_SYNTH_SPOKE_CLIPS)
    assert len(spokes) == 8 and set(manifest.spokes) == spokes
    assert manifest.hub == HUB
    assert set(manifest.edges) == {(a, b) for s in spokes for a, b in [(HUB, s), (s, HUB)]}
    assert all(name.startswith("synth_") for name in spokes)


def test_manifest_rejects_missing_edges_and_changed_files(manifest, tmp_path):
    with pytest.raises(ValueError, match="exactly one bridge"):
        replace(manifest, bridges=manifest.bridges[1:])
    for record in manifest.bridges:
        shutil.copy(HUB_DIR / record.file, tmp_path)
    moved = replace(manifest, directory=tmp_path, clip_dir=str((HUB_DIR / manifest.clip_dir).resolve()))
    assert hub.CradleHubManifest.load(moved.save()).bridges == manifest.bridges
    with (tmp_path / manifest.bridges[0].file).open("ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        hub.CradleHubManifest.load(tmp_path)


def stored_chain():
    return hub.HubChain.load(HUB_DIR / "chains" / f"chain_{PAIR[0]}__{PAIR[1]}.npz")


def test_reversal_chain_has_continuous_poses_and_aligned_commands(manifest):
    chain = stored_chain()
    a, b = PAIR
    assert chain.phase_names == (a, f"bridge_in_{a}", HUB, f"bridge_out_{b}", b)
    clip = chain.clip
    omega = chain.omega_cmd_palm
    assert omega.shape == (clip.num_frames, 3)
    assert (omega[:, 1:] == 0).all()
    assert omega[0, 0] > 0 > omega[-1, 0]
    assert np.min(np.sum(clip.pen_quat_palm[1:] * clip.pen_quat_palm[:-1], axis=1)) > 0.98
    assert np.max(np.abs(clip.joint_vel) / hand.VELOCITY_LIMIT) < 1
    end = 0
    for part, source in zip(chain.segment_slices, (a, None, None, b, b), strict=True):
        assert part.start == end < part.stop
        expected = 0 if source is None else hub.pure_palm_command(manifest.clip(source))[0]
        assert (omega[part, 0] == expected).all()
        if end:
            for poses, limit in [(clip.joint_pos, 0.12), (clip.pen_pos_palm, 0.0025)]:
                acceleration = np.diff(poses[end - 2:end + 3], 2, axis=0)
                assert np.linalg.norm(acceleration, axis=1).max() < limit
        end = part.stop
    assert end == clip.num_frames
    dwell = chain.segment_slices[2]
    assert dwell.stop - dwell.start == 40


@pytest.mark.slow
@pytest.mark.sim
def test_recompose_shipped_reversal_from_bridges(manifest):
    rebuilt = hub.compose_hub_chain(PAIR, manifest, dwell_frames=40, max_frames=900)
    expected = stored_chain()
    assert rebuilt.segment_slices == expected.segment_slices
    np.testing.assert_array_equal(rebuilt.omega_cmd_palm, expected.omega_cmd_palm)
    for name in ("joint_pos", "pen_pos_palm", "pen_quat_palm", "fingertip_pos_palm"):
        np.testing.assert_allclose(getattr(rebuilt.clip, name), getattr(expected.clip, name), atol=1e-6)


def test_gate_uses_only_the_proprioceptive_frame(blind_state):
    state = blind_state(4)
    hunting = (GATE.static_joint_vel_l2 + GATE.max_joint_vel_l2) / 2
    state.joint_vel[:, 0] = [0, hunting, hunting, GATE.max_joint_vel_l2 * 2]
    state.actuator_torque[2:, 0] = hand.EFFORT_LIMIT[0] * GATE.min_hold_torque_l2 * 2
    expected = [True, False, True, False]
    frame = blind.compute_blind_actor_step(state)
    corrupted = replace(
        state,
        pen_pos_palm=np.full((4, 3), np.nan),
        pen_quat_palm=np.full((4, 4), np.inf),
        pen_axis_palm=np.zeros((4, 3)),
        pen_lin_vel_palm=np.full((4, 3), 1e6),
        pen_ang_vel_palm=np.full((4, 3), 500.0),
        fingertip_contact_force=np.full((4, 5), np.nan),
        hand_link_contact_force=np.zeros((4, 16)),
    )
    for candidate in (state, corrupted):
        np.testing.assert_array_equal(blind.is_pen_cradled(candidate, GATE), expected)
        np.testing.assert_array_equal(blind.is_pen_cradled(candidate, GATE, frame=frame), expected)
    frame[0, 0] = np.nan
    assert not blind.is_pen_cradled(state, GATE, frame=frame)[0]


@pytest.fixture
def commands():
    rng = np.random.default_rng(0)
    gate = replace(GATE, min_hold_steps=3, max_bridge_fail_steps=5, max_spin_stall_steps=3)
    tracker = blind.SpinCommandTracker(2, replace(COMMAND, resample_interval_steps=None, cradle_bridge=gate))
    tracker.reset(rng, initial_cmd=CCW)
    return tracker, rng


def test_direct_speed_change_then_retarget_a_pending_reversal(commands):
    tracker, rng = commands
    tracker.request_command((3., 0., 0.))
    assert not tracker.bridging.any()
    np.testing.assert_array_equal(tracker.omega_cmd_palm[:, 0], 3.)
    tracker.request_command(CW, [0])
    np.testing.assert_array_equal(tracker.omega_cmd_palm[0], HOLD)
    tracker.step(rng, is_cradled=[True, True])
    tracker.request_command((-3., 0., 0.), [0])
    assert tracker.bridging[0] and tracker.cradle_streak[0] == 1
    assert tracker.pending_omega_cmd_palm[0, 0] == -3
    tracker.step(rng, is_cradled=[True, True])
    assert tracker.bridging[0]
    omega, changed = tracker.step(rng, is_cradled=[True, True])
    np.testing.assert_array_equal(changed, [True, False])
    np.testing.assert_array_equal(omega[:, 0], [-3, 3])
    assert not tracker.pending_omega_cmd_palm.any()


def test_release_needs_consecutive_frames_and_reset_is_per_row(commands):
    tracker, rng = commands
    tracker.request_command(CW)
    for stable in [True, False, True, True]:
        tracker.step(rng, is_cradled=[True, stable])
    np.testing.assert_array_equal(tracker.bridges_completed, [1, 0])
    np.testing.assert_array_equal(tracker.cradle_streak, [0, 2])
    tracker.reset(rng, [0], initial_cmd=CCW)
    assert tracker.bridging[1] and not tracker.bridges_completed.any()
    omega, changed = tracker.step(rng, is_cradled=[False, True])
    np.testing.assert_array_equal(changed, [False, True])
    np.testing.assert_array_equal(omega, [CCW, CW])
    assert not tracker.bridge_stuck.any()  # The last allowed frame can release.
    assert not tracker.bridge_steps.any()


def test_scheduled_reversal_waits_a_full_interval_after_release():
    spec = replace(COMMAND, speed_range_rad_s=(2., 2.), allow_reverse=False, hold_prob=0.,
                   resample_interval_steps=(2, 2), cradle_bridge=replace(GATE, min_hold_steps=2))
    tracker = blind.SpinCommandTracker(1, spec)
    rng = np.random.default_rng(1)
    tracker.reset(rng, initial_cmd=CW)
    for expected in [CW, HOLD, HOLD, CCW]:
        omega, _ = tracker.step(rng, is_cradled=[True])
        np.testing.assert_array_equal(omega[0], expected)
    assert tracker.steps_until_resample[0] == 2 and tracker.bridges_completed[0] == 1


def test_hold_and_bridge_suppress_spin_stall_but_bridge_can_time_out(commands, blind_state):
    tracker, rng = commands
    tracker.reset(rng, [1], initial_cmd=HOLD)
    tracker.request_command(CW, [0])
    for step in range(1, 6):
        assert not tracker.update_spin_stall(np.zeros((2, 3))).any()
        tracker.step(rng, is_cradled=[False, True])
        np.testing.assert_array_equal(tracker.bridge_stuck, [step == 5, False])
    terminated, truncated, reasons = blind.compute_blind_terminations(
        blind_state(2), [5, 5], bridge_stuck=tracker.bridge_stuck, spin_stuck=tracker.spin_stuck,
    )
    np.testing.assert_array_equal(terminated, [True, False])
    assert reasons["bridge_stuck"][0] and not reasons["spin_stuck"].any()
    assert not truncated.any()
    tracker.reset(rng, [0], initial_cmd=CW)
    assert not tracker.bridge_stuck.any()


def test_spin_stall_uses_signed_progress_and_restarts_on_command_change(commands, blind_state):
    tracker, _ = commands
    for step in range(1, 4):
        stuck = tracker.update_spin_stall(np.array([CW, CCW]))
        np.testing.assert_array_equal(stuck, [step == 3, False])
    terminated, truncated, reasons = blind.compute_blind_terminations(
        blind_state(2), [3, 3], spin_stuck=stuck,
    )
    np.testing.assert_array_equal(terminated, [True, False])
    assert reasons["spin_stuck"][0] and not truncated.any()
    tracker.request_command((3., 0., 0.))
    assert not tracker.update_spin_stall(np.zeros((2, 3))).any()
    np.testing.assert_array_equal(tracker.spin_stall_steps, [1, 1])
    tracker.update_spin_stall(np.array([CCW, HOLD]))
    np.testing.assert_array_equal(tracker.spin_stall_steps, [0, 2])


def test_drift_cost_starts_at_the_gate_radius_and_saturates(blind_state):
    state = blind_state(6)
    state.pen_pos_palm[:, 1] += [0., 0.0349, 0.035, 0.0525, 0.070, 0.14]
    state.omega_cmd_palm[-1] = HOLD
    plain_reward, plain = blind.compute_blind_rewards(state)
    reward, terms = blind.compute_blind_rewards(state, bridge=GATE)
    assert not plain["pen_drift"].any()
    cost = terms["pen_drift"]
    np.testing.assert_allclose(cost / 0.02, -2 * np.array([0, 0, 0, 0.25, 1, 4]), atol=1e-12)
    np.testing.assert_allclose(reward - plain_reward, cost, atol=1e-7)
