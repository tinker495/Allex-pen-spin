"""Cross-backend CPU parity between Gymnasium (MuJoCo), mjlab (MuJoCo Warp), and optional Isaac Lab."""

from copy import deepcopy
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.dr_spec import DR_SPEC_PRESETS
from allex_pen_spin.registration import register_all
from allex_pen_spin.training.tasks import TASK_BACKEND_ENV_IDS, with_env_kwargs

pytestmark = [pytest.mark.slow, pytest.mark.sim]

MIMIC_GYM = "AllexPenSpin-MultiAxis-Gym-Play-v0"
MIMIC_MJLAB = "AllexPenSpin-MultiAxis-Mjlab-Play-v0"
BLIND_GYM = "AllexPenSpin-BlindCradleHub-Gym-Play-v0"
BLIND_MJLAB = "AllexPenSpin-BlindCradleHub-Mjlab-Play-v0"


def _make_pair(task_kind: str, *, dr_spec: str = "nominal"):
    pytest.importorskip("mjlab")
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg

    from allex_pen_spin.training.env_adapter import _with_mjlab_env_kwargs

    register_all("gymnasium")
    register_all("mjlab")
    if task_kind == "mimic":
        g_env = gym.make(MIMIC_GYM, fixed_clip=0)
        cfg = deepcopy(load_env_cfg(MIMIC_MJLAB))
        cfg.commands["motion"].fixed_clip = 0
        cfg.scene.num_envs = 2
        m_env = ManagerBasedRlEnv(cfg, device="cpu")
    else:
        omega = (2.5, 0.0, 0.0)
        g_env = gym.make(BLIND_GYM, fixed_omega_cmd=omega, dr_spec=dr_spec)
        cfg = deepcopy(load_env_cfg(BLIND_MJLAB))
        cfg = _with_mjlab_env_kwargs(cfg, {"dr_spec": dr_spec}, BLIND_MJLAB)
        cfg.commands["spin"].options = replace(cfg.commands["spin"].options, fixed_omega_cmd=omega)
        cfg.scene.num_envs = 2
        m_env = ManagerBasedRlEnv(cfg, device="cpu")
    return g_env, m_env, torch


def _active_dofs_and_actuators(g_env, m_env):
    g_model, m_mj = g_env.unwrapped.model, m_env.sim.mj_model
    g_dofs = [g_model.joint(n).dofadr[0] for n in hand.ACTIVE_JOINT_NAMES]
    m_dofs = [m_mj.joint(f"hand/{n}").dofadr[0] for n in hand.ACTIVE_JOINT_NAMES]
    g_act = [g_model.actuator(n).id for n in hand.ACTUATOR_NAMES]
    m_act = [m_mj.actuator(f"hand/{n}").id for n in hand.ACTUATOR_NAMES]
    return g_dofs, m_dofs, g_act, m_act


@pytest.mark.mjlab
@pytest.mark.parametrize("task_kind,dims", [("mimic", (187, 340)), ("blind_cradle_hub", (801, 294))])
def test_gym_and_mjlab_initial_state_obs_and_rollout_parity(task_kind, dims):
    g_env, m_env, torch = _make_pair(task_kind)
    try:
        g_obs, _ = g_env.reset(seed=0)
        m_obs, _ = m_env.reset(seed=0)
        assert (g_obs["actor"].shape, g_obs["critic"].shape) == ((dims[0],), (dims[1],))
        assert (tuple(m_obs["actor"].shape), tuple(m_obs["critic"].shape)) == ((2, dims[0]), (2, dims[1]))
        np.testing.assert_allclose(g_obs["actor"], m_obs["actor"][0].cpu().numpy(), atol=1e-5)
        np.testing.assert_allclose(g_obs["critic"], m_obs["critic"][0].cpu().numpy(), atol=1e-3)
        np.testing.assert_allclose(m_obs["actor"][0].cpu().numpy(), m_obs["actor"][1].cpu().numpy(), atol=1e-6)

        action = np.linspace(-0.2, 0.2, hand.NUM_ACTIVE, dtype=np.float32)
        m_action = torch.as_tensor(action).repeat(2, 1)
        cmd_key = "motion" if task_kind == "mimic" else "spin"
        for _ in range(4):
            g_obs, g_rew, g_term, g_trunc, _ = g_env.step(action)
            m_obs, m_rew, m_term, m_trunc, _ = m_env.step(m_action)
            assert (bool(g_term), bool(g_trunc)) == (bool(m_term[0]), bool(m_trunc[0]))
            assert abs(float(g_rew) - float(m_rew[0])) < 5e-3
            g_state = g_env.unwrapped.get_state()
            m_state = m_env.command_manager.get_term(cmd_key).outcome().state
            np.testing.assert_allclose(g_state.joint_pos[0], m_state.joint_pos[0].cpu().numpy(), atol=1e-2)
            np.testing.assert_allclose(g_state.pen_pos_palm[0], m_state.pen_pos_palm[0].cpu().numpy(), atol=5e-3)
            np.testing.assert_allclose(g_state.joint_target[0], m_state.joint_target[0].cpu().numpy(), atol=1e-5)
    finally:
        g_env.close()
        m_env.close()


@pytest.mark.mjlab
@pytest.mark.parametrize("task_kind,cmd_key", [("mimic", "motion"), ("blind_cradle_hub", "spin")])
def test_contact_sensor_ordering_parity(task_kind, cmd_key):
    from allex_pen_spin.backends.mjlab_env.scene import PEN_CONTACTS

    g_env, m_env, torch = _make_pair(task_kind)
    try:
        g_env.reset(seed=0)
        m_env.reset(seed=0)
        cmd = m_env.command_manager.get_term(cmd_key)
        raw_links = [name.split("/")[-1] for name in m_env.scene[PEN_CONTACTS].primary_names]
        assert len(raw_links) == hand.NUM_HAND_CONTACT_LINKS
        assert set(raw_links) == set(hand.HAND_CONTACT_LINK_NAMES)
        ordered = tuple(raw_links[int(i)] for i in cmd._force_columns.cpu().tolist())
        assert ordered == hand.HAND_CONTACT_LINK_NAMES
        assert tuple(cmd._distal_indices.cpu().tolist()) == hand.DISTAL_CONTACT_INDICES

        zeros = np.zeros(hand.NUM_ACTIVE, dtype=np.float32)
        g_env.step(zeros)
        m_env.step(torch.zeros((2, hand.NUM_ACTIVE)))
        g_state = g_env.unwrapped.get_state()
        m_state = cmd.outcome().state
        g_links = g_state.hand_link_contact_force[0]
        m_links = m_state.hand_link_contact_force[0].cpu().numpy()
        assert g_links.shape == m_links.shape == (hand.NUM_HAND_CONTACT_LINKS,)
        assert np.isfinite(g_links).all() and np.isfinite(m_links).all()
        assert (g_links >= 0).all() and (m_links >= 0).all()
        np.testing.assert_array_equal(g_state.fingertip_contact_force[0], g_links[list(hand.DISTAL_CONTACT_INDICES)])
        np.testing.assert_allclose(
            m_state.fingertip_contact_force[0].cpu().numpy(),
            m_links[list(hand.DISTAL_CONTACT_INDICES)],
            atol=1e-6,
        )
    finally:
        g_env.close()
        m_env.close()


@pytest.mark.mjlab
@pytest.mark.parametrize("task_kind", ["mimic", "blind_cradle_hub"])
def test_termination_and_failure_precedence_parity(task_kind):
    g_env, m_env, torch = _make_pair(task_kind)
    try:
        zeros = np.zeros(hand.NUM_ACTIVE, dtype=np.float32)
        m_zeros = torch.zeros((2, hand.NUM_ACTIVE))
        cmd_key = "motion" if task_kind == "mimic" else "spin"
        for failed in (False, True):
            if task_kind == "mimic":
                last_before = int(g_env.unwrapped.library.lengths[0]) - 2
                g_env.reset(seed=0, options={"clip": g_env.unwrapped.library.names[0], "frame": last_before})
                m_env.reset(seed=0)
                cmd = m_env.command_manager.get_term(cmd_key)
                cmd.clip_ids[:] = 0
                cmd.time_steps[:] = last_before
                horizon_key = "clip_completed"
            else:
                g_env.reset(seed=0)
                m_env.reset(seed=0)
                limit = g_env.unwrapped.task_spec.timing.max_episode_steps
                g_env.unwrapped._episode.steps = limit - 1
                m_env.episode_length_buf[:] = round(m_env.max_episode_length_s / m_env.step_dt) - 1
                horizon_key = "time_out"

            if failed:
                g_env.unwrapped.data.joint("pen_freejoint").qpos[2] -= 0.3
                pen_q = m_env.sim.mj_model.joint("pen/pen_freejoint").qposadr[0]
                m_env.sim.data.qpos[:, pen_q + 2] -= 0.3

            _, _, g_term, g_trunc, _ = g_env.step(zeros)
            _, _, m_term, m_trunc, _ = m_env.step(m_zeros)
            assert (bool(g_term), bool(g_trunc)) == (failed, not failed)
            assert (bool(m_term[0]), bool(m_trunc[0])) == (failed, not failed)
            m_cond = m_env.command_manager.get_term(cmd_key).outcome().conditions
            assert bool(g_env.unwrapped.conditions["dropped"]) is failed
            assert bool(m_cond["dropped"][0]) is failed
            assert bool(m_cond[horizon_key][0]) is (not failed)
            if not failed:
                assert bool(g_env.unwrapped.conditions[horizon_key])
    finally:
        g_env.close()
        m_env.close()


@pytest.mark.mjlab
@pytest.mark.parametrize("task_key,dr_kwargs", [
    ("mimic", {}),
    ("blind_cradle_hub", {"dr_spec": "geared_low_grip"}),
])
def test_evaluation_context_restores_training_state_in_both_backends(task_key, dr_kwargs):
    pytest.importorskip("mjlab")
    from allex_pen_spin.training.env_adapter import AllexEnvAdapter

    # mjlab vectorized reuse_for_eval=True
    m_id = with_env_kwargs(TASK_BACKEND_ENV_IDS[task_key]["mjlab"], dr_kwargs)
    m_adapter = AllexEnvAdapter(m_id, backend="mjlab", device="cpu", jax_arrays=False, reuse_for_eval=True)
    m_spec = m_adapter.prepare_envs(num_workers=2, seed=3)
    m_env = m_spec.env
    try:
        assert m_env is m_spec.eval_env
        step_act = np.full((2, hand.NUM_ACTIVE), 0.1, dtype=np.float32)
        for _ in range(3):
            m_env.step(step_act)
            m_env.get_result()
        before_obs = {k: np.array(v, copy=True) for k, v in m_env.current_obs().items()}
        before_qpos = m_env.env.sim.data.qpos.clone().cpu().numpy()
        before_qvel = m_env.env.sim.data.qvel.clone().cpu().numpy()

        with m_env.evaluation_context():
            m_env.reset(seed=99)
            for _ in range(4):
                m_env.step(np.full((2, hand.NUM_ACTIVE), -0.4, dtype=np.float32))
                m_env.get_result()

        for k, expected in before_obs.items():
            np.testing.assert_array_equal(m_env.current_obs()[k], expected)
        np.testing.assert_array_equal(m_env.env.sim.data.qpos.cpu().numpy(), before_qpos)
        np.testing.assert_array_equal(m_env.env.sim.data.qvel.cpu().numpy(), before_qvel)
    finally:
        m_env.close()

    # Gym single-env reuse_for_eval=True
    g_id = with_env_kwargs(TASK_BACKEND_ENV_IDS[task_key]["gymnasium"], dr_kwargs)
    g_adapter = AllexEnvAdapter(g_id, backend="gymnasium", device="cpu", jax_arrays=False, reuse_for_eval=True)
    g_spec = g_adapter.prepare_envs(num_workers=1, seed=3)
    g_env = g_spec.env
    try:
        assert g_env is g_spec.eval_env
        g_env.reset(seed=3)
        act1 = np.full((hand.NUM_ACTIVE,), 0.1, dtype=np.float32)
        for _ in range(3):
            g_env.step(act1)
        before_qpos = g_env.unwrapped.data.qpos.copy()
        before_qvel = g_env.unwrapped.data.qvel.copy()

        with g_env.evaluation_context():
            g_env.reset(seed=99)
            for _ in range(4):
                g_env.step(np.full((hand.NUM_ACTIVE,), -0.4, dtype=np.float32))

        np.testing.assert_array_equal(g_env.unwrapped.data.qpos, before_qpos)
        np.testing.assert_array_equal(g_env.unwrapped.data.qvel, before_qvel)
    finally:
        g_env.close()


@pytest.mark.mjlab
@pytest.mark.parametrize("preset,kp,kv,friction,damping", [
    ("allex_low_grip", 0.1, 0.2, 1.0, 0.0),
    ("geared_low_grip", 0.1, 0.2, 8.0, 0.08),
    ("geared_nominal", 1.0, 1.0, 8.0, 0.08),
])
def test_deterministic_hardware_presets_match_across_gym_and_mjlab(preset, kp, kv, friction, damping):
    pytest.importorskip("mjlab")
    from allex_pen_spin.training.env_adapter import AllexEnvAdapter

    spec_dr = DR_SPEC_PRESETS[preset]
    assert spec_dr.enabled and not spec_dr.disturbance.enabled and not spec_dr.enable_vanish_reappear
    register_all("gymnasium")
    g_env = gym.make("AllexPenSpin-BlindCradleHub-Gym-v0", dr_spec=preset)
    m_id = with_env_kwargs("AllexPenSpin-BlindCradleHub-Mjlab-v0", {"dr_spec": preset})
    m_adapter = AllexEnvAdapter(m_id, backend="mjlab", device="cpu", jax_arrays=False, reuse_for_eval=True)
    m_spec = m_adapter.prepare_envs(num_workers=2, seed=5)
    m_vec = m_spec.env
    m_raw = m_vec.env
    try:
        g_dofs, m_dofs, g_act, m_act = _active_dofs_and_actuators(g_env, m_raw)
        g_model, m_model = g_env.unwrapped.model, m_raw.sim.model
        for seed in (5, 42):
            g_env.reset(seed=seed)
            m_vec.reset(seed=seed)
            for row in range(2):
                np.testing.assert_allclose(m_model.dof_frictionloss[row, m_dofs].cpu().numpy(), hand.FRICTIONLOSS * friction, rtol=1e-6)
                np.testing.assert_allclose(m_model.dof_damping[row, m_dofs].cpu().numpy(), damping, atol=1e-6)
                np.testing.assert_allclose(m_model.dof_armature[row, m_dofs].cpu().numpy(), hand.ARMATURE, rtol=1e-6)
                np.testing.assert_allclose(m_model.actuator_gainprm[row, m_act, 0].cpu().numpy(), hand.KP * kp, rtol=1e-6)
                np.testing.assert_allclose(m_model.actuator_biasprm[row, m_act, 1].cpu().numpy(), -hand.KP * kp, rtol=1e-6)
                np.testing.assert_allclose(m_model.actuator_biasprm[row, m_act, 2].cpu().numpy(), -hand.KV * kv, rtol=1e-6)

                np.testing.assert_allclose(m_model.dof_frictionloss[row, m_dofs].cpu().numpy(), g_model.dof_frictionloss[g_dofs], atol=1e-6)
                np.testing.assert_allclose(m_model.dof_damping[row, m_dofs].cpu().numpy(), g_model.dof_damping[g_dofs], atol=1e-6)
                np.testing.assert_allclose(m_model.dof_armature[row, m_dofs].cpu().numpy(), g_model.dof_armature[g_dofs], atol=1e-6)
                np.testing.assert_allclose(m_model.actuator_gainprm[row, m_act, 0].cpu().numpy(), g_model.actuator_gainprm[g_act, 0], atol=1e-5)
                np.testing.assert_allclose(m_model.actuator_biasprm[row, m_act, 1:3].cpu().numpy(), g_model.actuator_biasprm[g_act, 1:3], atol=1e-5)
                np.testing.assert_allclose(m_model.dof_invweight0[row, m_dofs].cpu().numpy(), g_model.dof_invweight0[g_dofs], rtol=1e-5)
            cmd = m_raw.command_manager.get_term("spin")
            np.testing.assert_array_equal(cmd.dr["encoder_bias_rad"].cpu().numpy(), 0.0)
    finally:
        g_env.close()
        m_vec.close()


def test_isaaclab_lazy_registration_and_adapter_guards():
    import sys

    from allex_pen_spin.training.env_adapter import AllexEnvAdapter

    had_isaac = "isaaclab" in sys.modules
    register_all("isaaclab")
    for table in TASK_BACKEND_ENV_IDS.values():
        assert table["isaaclab"] in gym.registry
    if not had_isaac:
        assert "isaaclab" not in sys.modules

    with pytest.raises(ValueError, match="PhysX"):
        AllexEnvAdapter(TASK_BACKEND_ENV_IDS["mimic"]["isaaclab"], backend="isaaclab", reuse_for_eval=True)
    adapter = AllexEnvAdapter(TASK_BACKEND_ENV_IDS["mimic"]["isaaclab"], backend="isaaclab", device="cpu", jax_arrays=False)
    with pytest.raises(ValueError, match="num_workers >= 2"):
        adapter.prepare_envs(num_workers=1)


@pytest.mark.isaaclab
def test_isaaclab_registration_and_cfg_smoke():
    pytest.importorskip("isaaclab")
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    register_all("isaaclab")
    for task_key in ("mimic", "blind_cradle_hub"):
        env_id = TASK_BACKEND_ENV_IDS[task_key]["isaaclab"]
        assert env_id in gym.registry
        cfg = parse_env_cfg(env_id, device="cpu", num_envs=2)
        assert cfg.scene.num_envs == 2
