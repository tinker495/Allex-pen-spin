"""Numerical contracts shared by the simulator, student and teacher."""

from dataclasses import fields, replace

import numpy as np
import pytest

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import blind_spec as blind
from allex_pen_spin.core import task_spec as task
from allex_pen_spin.core.dr_spec import NOMINAL_DR
from allex_pen_spin.core.motion import AdaptiveStartSampler, ReferenceFrame
from allex_pen_spin.core.rotations import rotvec_to_matrix


@pytest.mark.parametrize("mode", ["quartic", "linear"])
def test_joint_order_coupling_and_gradient(mode):
    assert (hand.NUM_ACTIVE, hand.NUM_PASSIVE) == (15, 5)
    q = np.linspace(hand.JOINT_LOWER, hand.JOINT_UPPER, 51)
    assert np.all(hand.JOINT_LOWER < hand.DEFAULT_JOINT_POS)
    assert np.all(hand.DEFAULT_JOINT_POS < hand.JOINT_UPPER)
    full = hand.expand_joints(q, mode)
    assert full.shape == (51, 20)
    np.testing.assert_array_equal(full[:, hand.ACTIVE_IN_FULL], q)
    coeffs = hand.COUPLING_POLYCOEF[mode]
    for finger, parent in enumerate(hand.COUPLING_PARENT):
        polynomial = np.polynomial.Polynomial(coeffs[finger])
        assert polynomial.trim().degree() == (4 if mode == "quartic" else 1)
        np.testing.assert_allclose(
            full[:, hand.PASSIVE_IN_FULL[finger]], polynomial(q[:, parent]), atol=1e-12
        )
    eps = 1e-6
    numeric = (hand.eval_coupled_joints(q + eps, mode) - hand.eval_coupled_joints(q - eps, mode)) / (2 * eps)
    assert (numeric > 0).all()
    np.testing.assert_allclose(hand.coupled_joint_gradient(q, mode), numeric, atol=1e-8)


@pytest.mark.parametrize("mode", ["quartic", "linear"])
def test_tip_velocities_are_directional_derivatives(mode):
    rng = np.random.default_rng(123)
    q = rng.uniform(hand.JOINT_LOWER, hand.JOINT_UPPER, (8, 15))
    v = rng.uniform(-hand.VELOCITY_LIMIT, hand.VELOCITY_LIMIT, q.shape)
    pos, vel = hand.fingertip_fk_and_vel_palm(q, v, mode)
    assert pos.shape == vel.shape == (8, 5, 3)
    np.testing.assert_allclose(pos, hand.fingertip_fk_palm(q, mode))
    dt = 1e-6
    before, after = [hand.fingertip_fk_palm(q + t * v, mode) for t in (-dt, dt)]
    np.testing.assert_allclose(vel, (after - before) / (2 * dt), atol=1e-8)
    i, j = np.triu_indices(5, 1)
    distances = np.linalg.norm(pos[:, i] - pos[:, j], axis=-1)
    np.testing.assert_allclose(hand.fingertip_pairwise_distances(pos), distances)


def test_mimic_filters_residual_before_adding_the_moving_reference():
    base = np.tile(hand.DEFAULT_JOINT_POS, (2, 1))
    zero = np.zeros_like(base)
    target, filtered = task.compute_joint_target(zero, zero, base)
    np.testing.assert_array_equal(target, base)
    action = np.stack([np.ones(15), -np.ones(15)])
    _, filtered = task.compute_joint_target(3 * action, filtered, base)
    np.testing.assert_allclose(filtered, 0.3 * action * task.DEFAULT_TASK.action.scale)
    moved = base + 0.02
    target, decayed = task.compute_joint_target(zero, filtered, moved)
    np.testing.assert_allclose(decayed, 0.7 * filtered)
    np.testing.assert_allclose(target, np.clip(moved + decayed, hand.JOINT_LOWER, hand.JOINT_UPPER))
    limits = np.stack([hand.JOINT_UPPER, hand.JOINT_LOWER])
    np.testing.assert_array_equal(task.compute_joint_target(action, filtered, limits)[0], limits)


def test_blind_full_range_inverse_and_filter():
    grid = np.linspace(-1, 1, 31)[:, None] * np.ones(15)
    targets = blind.action_to_affine_rom_target(grid)
    limits = np.stack([hand.JOINT_LOWER, hand.JOINT_UPPER])
    np.testing.assert_allclose(targets[[0, -1]], limits, atol=1e-12)
    np.testing.assert_allclose(blind.joint_pos_to_affine_action(targets), grid, atol=1e-12)
    assert (np.diff(targets, axis=0) > 0).all()
    previous = blind.init_blind_action_state(2)
    np.testing.assert_array_equal(previous[0], hand.DEFAULT_JOINT_POS)
    target, state = blind.compute_blind_joint_target(5 * grid[[0, -1]], previous)
    np.testing.assert_allclose(target, 0.65 * previous + 0.35 * limits)
    np.testing.assert_allclose(state, target)
    for _ in range(40):
        target, state = blind.compute_blind_joint_target(grid[[0, -1]], state)
    np.testing.assert_allclose(target, limits, atol=1e-6)


@pytest.fixture
def tracking(blind_state):
    state = blind_state(2)
    current = task.PenSpinState(**{f.name: getattr(state, f.name) for f in fields(task.PenSpinState)})
    ref = ReferenceFrame(
        **{f.name: getattr(state, f.name) for f in fields(ReferenceFrame) if hasattr(state, f.name)},
        next_pen_pos_palm=state.pen_pos_palm,
        next_pen_axis_palm=state.pen_axis_palm,
        future5_pen_pos_palm=state.pen_pos_palm + 0.01,
        future5_pen_axis_palm=state.pen_axis_palm,
        future10_pen_pos_palm=state.pen_pos_palm + 0.02,
        future10_pen_axis_palm=state.pen_axis_palm,
    )
    return current, ref


def mimic_observations(state, ref):
    terms = task.compute_observation_terms(state, ref)
    return (
        task.assemble_observation(terms, task.ACTOR_OBSERVATIONS),
        task.assemble_observation(terms, task.CRITIC_OBSERVATIONS),
    )


def test_mimic_layout_and_lookahead(tracking):
    state, ref = tracking
    actor, critic = mimic_observations(state, ref)
    assert actor.shape == (2, 187) and critic.shape == (2, 340)
    assert actor.dtype == critic.dtype == np.float32
    np.testing.assert_array_equal(critic[:, :187], actor)
    np.testing.assert_allclose(actor[:, 126:141], ref.joint_pos)
    for start, pos in [(168, ref.future5_pen_pos_palm), (174, ref.future10_pen_pos_palm)]:
        np.testing.assert_allclose(actor[:, start:start+6], task.pen_pose_features(pos, ref.pen_axis_palm))


def test_mimic_cylinder_end_swap_preserves_tracking(tracking):
    state, ref = tracking
    swapped = replace(state, pen_axis_palm=-state.pen_axis_palm)
    for a, b in zip(mimic_observations(state, ref), mimic_observations(swapped, ref), strict=True):
        np.testing.assert_array_equal(a, b)
    reward = task.compute_rewards(state, ref)[0]
    np.testing.assert_allclose(task.compute_rewards(swapped, ref)[0], reward)
    assert not task.compute_terminations(swapped, ref, False, 0)[0].any()
    off = replace(state, pen_pos_palm=state.pen_pos_palm + [0, 0.056, 0])
    assert (task.compute_rewards(off, ref)[0] < reward).all()
    assert task.compute_terminations(off, ref, False, 0)[2]["pen_pos_limit"].all()


def test_dilated_history_wraparound_partial_reset_and_pure_reads():
    history = blind.ProprioHistoryBuffer(2, blind.BlindHistorySpec())
    frame = np.arange(120, dtype=np.float32).reshape(2, 60)
    history.reset(initial_frame=frame)
    np.testing.assert_array_equal(history.read(), np.repeat(frame[:, None], 32, axis=1))
    for i in range(1, 69):
        history.push(frame + i)
    ages = np.array([31, 25, 20, 15, 11, 8, 6, 4, 3, 2, 1, 0])
    expected = frame[:, None] + (68 - ages)[None, :, None]
    np.testing.assert_array_equal(history.read_taps(), expected)
    flat = history.read_flat()
    np.testing.assert_array_equal(flat, expected.reshape(2, 720))
    flat[:] = -1
    np.testing.assert_array_equal(history.read_flat(), expected.reshape(2, 720))
    history.reset(env_ids=[1], initial_frame=frame[1:])
    history.push(frame + 69)
    np.testing.assert_array_equal(history.read_taps()[0], expected[0] + 1)
    np.testing.assert_array_equal(history.read()[1, :-1], np.tile(frame[1], (31, 1)))
    np.testing.assert_array_equal(history.read()[1, -1], frame[1] + 69)


def blind_observations(state):
    history = blind.ProprioHistoryBuffer(len(state.joint_pos), blind.BlindHistorySpec())
    history.reset(initial_frame=blind.compute_blind_actor_step(state))
    obs = blind.assemble_blind_observations(state, history, dr_spec=NOMINAL_DR)
    return obs["actor"], obs["critic"], blind.compute_blind_aux_targets(state)


def test_blind_actor_cannot_see_privileged_state(blind_state):
    state = blind_state(2)
    actor, critic, aux = blind_observations(state)
    assert actor.shape == (2, 801) and critic.shape == (2, 294) and aux.shape == (2, 23)
    assert actor.dtype == critic.dtype == aux.dtype == np.float32
    changed = replace(
        state,
        pen_pos_palm=state.pen_pos_palm + 0.04,
        pen_axis_palm=np.roll(state.pen_axis_palm, 1, axis=-1),
        pen_quat_palm=np.roll(state.pen_quat_palm, 1, axis=-1),
        pen_ang_vel_palm=-state.pen_ang_vel_palm,
        pen_lin_vel_palm=state.pen_lin_vel_palm + 1,
        fingertip_pos_palm=state.fingertip_pos_palm + 0.05,
        hand_link_contact_force=np.full((2, 16), 8.0),
        fingertip_contact_force=np.zeros((2, 5)),
    )
    other, privileged, labels = blind_observations(changed)
    np.testing.assert_array_equal(actor, other)
    assert not np.array_equal(critic, privileged)
    assert not np.array_equal(aux, labels)
    reverse = replace(state, omega_cmd_palm=-state.omega_cmd_palm)
    commanded = blind_observations(reverse)[0]
    np.testing.assert_array_equal(commanded[:, :-3], actor[:, :-3])
    np.testing.assert_array_equal(commanded[:, -3:], -actor[:, -3:])
    assert commanded[:, -3:].any()


@pytest.mark.parametrize("speed", [3.0, 0.0, -3.0])
def test_signed_spin_about_tilted_axis_excludes_axial_twist(speed):
    axis = np.array([2., -1., 2.]) / 3
    initial = np.cross(axis, [0., 1., 0.])
    initial /= np.linalg.norm(initial)
    final = rotvec_to_matrix(axis * speed * 0.02) @ initial
    omega = blind.compute_axis_rotation_vector(initial, final, 0.02)
    np.testing.assert_allclose(omega, speed * axis, atol=1e-12)
    for pen in (initial, -initial):
        rate = blind.compute_transverse_spin_rate(omega + 30 * pen, pen, axis)
        assert rate == pytest.approx(speed, abs=1e-12)
    np.testing.assert_array_equal(blind.compute_axis_rotation_vector(initial, -initial, 0.02), 0)


def test_spin_progress_requires_direction_and_retention(blind_state):
    spin = blind_state()
    hold = replace(spin, pen_ang_vel_palm=np.zeros((1, 3)))
    reverse = replace(spin, pen_ang_vel_palm=-spin.pen_ang_vel_palm)
    fling = replace(
        spin, pen_pos_palm=spin.pen_pos_palm + [0, 0.1, 0],
        fingertip_contact_force=np.zeros((1, 5)),
    )

    def score(state):
        return blind.compute_blind_rewards(state)[0].item()

    assert score(fling) < score(hold) < score(spin)
    assert score(reverse) < score(spin)
    assert score(replace(hold, omega_cmd_palm=np.zeros((1, 3)))) > score(
        replace(spin, omega_cmd_palm=np.zeros((1, 3)))
    )
    retained = blind.compute_blind_reward_terms(spin)
    lost = blind.compute_blind_reward_terms(fling)
    for key in ("spin_axis_progress", "spin_vel_tracking"):
        assert 0 <= lost[key].item() < 0.05 * retained[key].item()


def test_divergence_has_finite_observations_and_failure_wins_timeout(tracking, blind_state):
    mimic, ref = tracking
    bad = dict(
        joint_vel=np.repeat([[np.nan], [1e6]], 15, axis=1),
        pen_pos_palm=np.repeat([[0.], [5.]], 3, axis=1),
        actuator_torque=np.full((2, 15), 1e5),
        pen_ang_vel_palm=np.full((2, 3), 1e10),
    )
    mimic = replace(mimic, **bad)
    student = replace(blind_state(2), **bad)
    for obs in (*mimic_observations(mimic, ref), *blind_observations(student)):
        assert np.isfinite(obs).all()
        assert np.abs(obs).max() <= 15
    for terminated, truncated, reasons in (
        task.compute_terminations(mimic, ref, True, 10000),
        blind.compute_blind_terminations(student, [10000, 10000]),
    ):
        assert reasons["unstable"].all() and terminated.all()
        assert not truncated.any()


def test_sampler_credits_all_crossed_windows_and_keeps_exploring():
    sampler = AdaptiveStartSampler(np.array([101, 51]), 0.02)
    np.testing.assert_allclose(sampler.probabilities(), 1 / 6)
    sampler.record(np.array([0, 1]), np.array([-30, 26]), np.array([60, 49]), np.array([True, False]))
    np.testing.assert_array_equal(sampler.trials, [1, 1, 1, 0, 0, 1])
    np.testing.assert_array_equal(sampler.failures, [0, 0, 1, 0, 0, 0])
    for _ in range(sampler.spec.update_steps):
        sampler.tick()
    assert not sampler.trials.any() and not sampler.failures.any()
    probability = sampler.probabilities()
    assert probability.argmax() == 2 and probability[2] > 1 / 6
    assert probability.min() >= 0.2 / 6 - 1e-12
    assert probability.sum() == pytest.approx(1)
    clips, steps = sampler.sample(5000, np.random.default_rng(0))
    assert (steps < np.array([100, 50])[clips]).all()
    assert (steps < 0).mean() == pytest.approx(0.15, abs=0.02)
