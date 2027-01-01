"""Training recipes, pipeline wiring, adapter contracts and DAgger distillation invariants."""

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

import train_pipeline
from allex_pen_spin import paths
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import blind_spec as blind
from allex_pen_spin.training.recipes import (
    COMPARISON_PHASES,
    NOMINAL_PHASES,
    PIPELINE_RECIPE_PATHS,
    DAggerRecipe,
    FlashSACRecipe,
    apply_recipe_overrides,
    load_recipe,
)
from allex_pen_spin.training.tasks import (
    HARDWARE_PRESETS,
    TASK_BACKEND_ENV_IDS,
    resolve_task_env_id,
    split_env_id,
    with_env_kwargs,
)

BLIND_ACTOR_DIM = blind.BlindHistorySpec().flat_dim + blind.BLIND_ACTOR_CURRENT_DIM


def test_recipe_and_pipeline_imports_stay_jax_and_torch_free():
    # A new interpreter, because other tests of this process may already have imported the learner.
    code = (
        "import sys, train_pipeline, allex_pen_spin.training as training\n"
        "assert training.PIPELINE_RECIPE_PATHS\n"
        "print(*sorted({'jax', 'flax', 'optax', 'torch'} & set(sys.modules)))"
    )
    search = os.pathsep.join(str(paths.REPO_ROOT / name) for name in ("src", "scripts"))
    done = subprocess.run(
        [sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": search}, capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert not done.stdout.split(), f"eagerly imported: {done.stdout}"


def test_all_eight_recipes_load_with_expected_contracts():
    config_files = sorted(p.stem for p in (paths.REPO_ROOT / "configs").glob("*.yaml"))
    expected = sorted((*NOMINAL_PHASES, *COMPARISON_PHASES))
    assert config_files == expected and len(config_files) == 8 and set(PIPELINE_RECIPE_PATHS) == set(expected)

    loaded = {name: load_recipe(path) for name, path in PIPELINE_RECIPE_PATHS.items()}
    for name, recipe in loaded.items():
        assert recipe.name == name
        json.dumps(recipe.to_dict(), allow_nan=False)

    dagger = loaded["blind_dagger"]
    assert isinstance(dagger, DAggerRecipe) and dagger.affine_label == "exact" and not dagger.obs_rms_norm
    assert dagger.aux_loss_weight > 0 and dagger.save_rlpd_dataset is not None
    assert dagger.total_labels == dagger.dagger_iters * dagger.num_envs * dagger.rollout_steps
    assert {"--no-obs-rms-norm", "--save-rlpd-dataset"} <= set(dagger.to_cli_args())

    synth, mimic = loaded["synth_mimic"], loaded["mimic"]
    assert isinstance(synth, FlashSACRecipe) and synth.resolved_lr_transition_steps == 62496
    assert isinstance(mimic, FlashSACRecipe)
    assert mimic.resolved_lr_transition_steps == (mimic.steps // mimic.train_freq) * mimic.gradient_steps

    for arm, preset in [
        ("blind_allex_low_grip", "allex_low_grip"),
        ("blind_geared_low_grip", "geared_low_grip"),
        ("blind_geared_nominal", "geared_nominal"),
    ]:
        recipe = loaded[arm]
        assert isinstance(recipe, FlashSACRecipe) and recipe.task == "blind_cradle_hub"
        assert recipe.init_actor_params == "runs/blind_rlpd/best" and recipe.offline_data is None and recipe.offline_ratio == 0.0
        base, kwargs = split_env_id(recipe.resolved_env_id)
        assert base == TASK_BACKEND_ENV_IDS["blind_cradle_hub"][recipe.backend] and kwargs == {"dr_spec": preset}


def test_task_resolution_and_env_kwargs_roundtrip():
    for task, table in TASK_BACKEND_ENV_IDS.items():
        assert set(table) == {"mjlab", "gymnasium", "isaaclab"}
        for backend, env_id in table.items():
            assert resolve_task_env_id(task.upper(), backend) == env_id
        assert resolve_task_env_id(task, "gym") == table["gymnasium"]
    assert resolve_task_env_id("Custom-Env-v0", "mjlab") == "Custom-Env-v0"

    base = TASK_BACKEND_ENV_IDS["blind_cradle_hub"]["mjlab"]
    assert with_env_kwargs(base, {}) == base and split_env_id(base) == (base, {})
    tagged = with_env_kwargs(base, {"dr_spec": "geared_low_grip", "fixed_clip": 0})
    assert split_env_id(tagged) == (base, {"dr_spec": "geared_low_grip", "fixed_clip": 0})
    assert split_env_id(with_env_kwargs(tagged, {"dr_spec": "allex_low_grip"})) == (
        base, {"dr_spec": "allex_low_grip", "fixed_clip": 0}
    )


def test_nominal_pipeline_chain_default_and_overridden_roots(tmp_path):
    stages = train_pipeline.resolve_pipeline_chain("all", {})
    assert tuple(stage.name for stage in stages) == NOMINAL_PHASES
    mimic, synth, dagger, foundation, mastery = stages
    assert synth.init_params == mimic.out and dagger.teacher == synth.out and mastery.init_params == foundation.out
    assert foundation.init_actor_params == str(Path(dagger.out) / "last")
    assert foundation.offline_data == mastery.offline_data == dagger.save_rlpd_dataset

    root = tmp_path / "rebuild"
    overridden = train_pipeline.resolve_pipeline_chain(
        "all", {"out": str(root), "backend": "gym", "seed": 7, "offline_ratio": 0.25}
    )
    m2, s2, d2, f2, r2 = overridden
    assert all(Path(s.out).parent == root and s.seed == 7 for s in overridden)
    assert s2.init_params == m2.out and d2.teacher == s2.out and r2.init_params == f2.out
    assert d2.backend == "gym" and d2.device == "cpu"
    expected_replay = str(root / "rlpd" / Path(dagger.save_rlpd_dataset).name)
    assert d2.save_rlpd_dataset == f2.offline_data == r2.offline_data == expected_replay
    assert f2.init_actor_params == str(Path(d2.out) / "last") and f2.offline_ratio == r2.offline_ratio == 0.25
    for rl_stage in (m2, s2, f2, r2):
        assert rl_stage.backend == "gymnasium" and rl_stage.device == "cpu" and rl_stage.compute_dtype == "float32"
        assert not rl_stage.jax_arrays and rl_stage.memory_backend == "cpu" and not rl_stage.reuse_for_eval

    custom_replay = str(tmp_path / "custom.npz")
    _, _, d3, f3, r3 = train_pipeline.resolve_pipeline_chain("all", {"offline_data": custom_replay})
    assert d3.save_rlpd_dataset == f3.offline_data == r3.offline_data == custom_replay

    isaac = apply_recipe_overrides(mimic, {"backend": "isaaclab"})
    assert isaac.backend == "isaaclab" and not isaac.reuse_for_eval and isaac.eval_num == isaac.eval_eps == 0
    assert isaac.resolved_env_id == TASK_BACKEND_ENV_IDS["mimic"]["isaaclab"]


def test_invalid_recipes_and_unknown_dr_presets_are_rejected(tmp_path):
    for content, pattern in [
        ("- a\n- b\n", "YAML mapping"),
        ("kind: ppo\n", "Unknown recipe kind"),
        ("kind: flashsac\nbogus_field: 1\n", "Unknown fields"),
    ]:
        bad = tmp_path / "bad.yaml"
        bad.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_recipe(bad)

    assert set(HARDWARE_PRESETS) == {"nominal", "allex_low_grip", "geared_low_grip", "geared_nominal"}
    for fn, pattern in [
        (lambda: FlashSACRecipe(env_kwargs={"dr_spec": "full_dr"}), "dr_spec"),
        (lambda: FlashSACRecipe(env_kwargs={"unknown_option": 1}), "env_kwargs"),
        (lambda: FlashSACRecipe(init_params="a", init_actor_params="b"), "mutually exclusive"),
        (lambda: FlashSACRecipe(backend="mujoco"), "Unsupported backend"),  # type: ignore[arg-type]
        (lambda: resolve_task_env_id("mimic", "bullet"), "Unsupported backend"),
        (lambda: FlashSACRecipe(offline_ratio=1.5), "offline_ratio"),
        (lambda: FlashSACRecipe(learning_rate=1e-4, learning_rate_end=2e-4), "learning_rate_end"),
        (lambda: FlashSACRecipe(compute_dtype="float16"), "compute_dtype"),  # type: ignore[arg-type]
        (lambda: DAggerRecipe(betas=(0.5, 0.0)), "betas"),
        (lambda: DAggerRecipe(aux_loss_weight=-0.1), "aux_loss_weight"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            fn()


class _CounterEnv(gym.Env):
    """Deterministic Dict-obs env whose counter separates terminal from post-reset observations."""

    def __init__(self, horizon: int, *, actor_dim: int = 4, critic_dim: int = 6, action_dim: int = 3):
        self.horizon, self.step_idx, self.episode = horizon, 0, 0
        self.observation_space = gym.spaces.Dict({
            "actor": gym.spaces.Box(-100.0, 100.0, (actor_dim,), np.float32),
            "critic": gym.spaces.Box(-100.0, 100.0, (critic_dim,), np.float32),
        })
        self.action_space = gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32)

    def _obs(self):
        v = float(self.episode * 10 + self.step_idx)
        return {k: np.full(s.shape, v if k == "actor" else -v, np.float32) for k, s in self.observation_space.items()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode, self.step_idx = self.episode + 1, 0
        return self._obs(), {}

    def step(self, action):
        self.step_idx += 1
        a = np.asarray(action, dtype=np.float32)
        return self._obs(), float(-np.sum(a * a)), self.step_idx >= self.horizon, False, {}


def test_gym_vector_adapter_captures_terminal_obs_and_normalizes_roles():
    from allex_pen_spin.training.env_adapter import AllexGymVectorizedEnv, normalize_observation

    raw = {"policy": np.ones(3, np.float32), "critic": np.zeros(5, np.float32)}
    assert set(normalize_observation(raw)) == {"actor_obs", "critic_obs"}
    assert set(normalize_observation(raw, share_actor_obs=True)) == {"unified_obs", "critic_obs"}

    vec = AllexGymVectorizedEnv(lambda s: _CounterEnv(2 if (s or 0) % 2 == 0 else 4), env_id="Counter-v0", num_workers=2, seed=0)
    try:
        np.testing.assert_array_equal(vec.current_obs()["actor_obs"][:, 0], [10.0, 10.0])
        zeros = np.zeros((2, 3), np.float32)
        vec.step(zeros)
        obs1, _, term1, trunc1, _ = vec.get_result()
        assert not term1.any() and not trunc1.any()
        np.testing.assert_array_equal(obs1["actor_obs"][:, 0], [11.0, 11.0])
        vec.step(zeros)
        term_obs, _, term2, trunc2, _ = vec.get_result()
        np.testing.assert_array_equal(term2, [True, False])
        assert not trunc2.any() and not vec.autoreset_mask(term2, trunc2, {}).any()
        np.testing.assert_array_equal(term_obs["actor_obs"][:, 0], [12.0, 12.0])
        np.testing.assert_array_equal(term_obs["critic_obs"][:, 0], [-12.0, -12.0])
        np.testing.assert_array_equal(vec.current_obs()["actor_obs"][:, 0], [20.0, 12.0])
    finally:
        vec.close()


def test_dagger_exact_affine_action_inverse():
    import torch
    import train_blind_dagger as dag

    spec = blind.DEFAULT_BLIND_TASK.action
    exact, direct = dag.ActionInverse(spec, "cpu", direct=False), dag.ActionInverse(spec, "cpu", direct=True)
    rng = np.random.default_rng(7)
    filtered = np.tile(hand.DEFAULT_JOINT_POS, (6, 1))
    raw_cmd = rng.uniform(hand.JOINT_LOWER + 0.02, hand.JOINT_UPPER - 0.02, filtered.shape)
    target = (1.0 - spec.ema_alpha) * filtered + spec.ema_alpha * raw_cmd
    t_target, t_filt = torch.as_tensor(target, dtype=torch.float32), torch.as_tensor(filtered, dtype=torch.float32)

    landed_exact, _ = blind.compute_blind_joint_target(exact(t_target, t_filt).numpy(), filtered, spec)
    landed_direct, _ = blind.compute_blind_joint_target(direct(t_target, t_filt).numpy(), filtered, spec)
    np.testing.assert_allclose(landed_exact, target, atol=1e-5)
    assert np.max(np.abs(landed_direct - target)) > 1e-2
    np.testing.assert_array_equal(exact(torch.full((1, 15), 100.0), t_filt[:1]).numpy(), np.ones((1, 15), np.float32))
    held = exact.hold(t_filt[:1]).numpy()
    np.testing.assert_allclose(blind.compute_blind_joint_target(held, filtered[:1], spec)[0], filtered[:1], atol=1e-6)


def test_dagger_training_motion_keeps_recorded_starts_and_appends_chain_poses():
    from types import SimpleNamespace

    import train_blind_dagger as dag

    recipe = load_recipe(PIPELINE_RECIPE_PATHS["blind_dagger"])
    args = SimpleNamespace(
        clips=recipe.clips, exclude_clips=(), clip_dir=None, start_states=None, hub_chains_dir=None,
        omega_cmd=recipe.omega_cmd, cmd_axis_jitter_deg=recipe.cmd_axis_jitter_deg,
    )
    base, recorded, base_commands = dag.load_training_motion(args, blind.PALM_CRADLE_HUB_CMD)
    args.start_states = paths.REPO_ROOT / recipe.start_states
    args.hub_chains_dir = paths.REPO_ROOT / recipe.hub_chains_dir
    library, starts, commands = dag.load_training_motion(args, blind.PALM_CRADLE_HUB_CMD)

    frames, rows = int(base.ends[-1]), int(recorded.count.sum())
    assert library.names[:base.num_clips] == base.names and library.num_clips > base.num_clips
    # The recipe's archive is also the default one of the clip set. Chains add exactly one pose per frame.
    np.testing.assert_array_equal(starts.count[:frames], recorded.count)
    np.testing.assert_array_equal(starts.count[frames:], 1)
    for name, array in recorded.arrays.items():
        np.testing.assert_array_equal(starts.arrays[name][:rows], array)
    np.testing.assert_array_equal(starts.arrays["joint_pos"][rows:].astype(np.float32), library.arrays["joint_pos"][frames:])

    assert commands.shape == (int(library.ends[-1]), 3) and commands.dtype == np.float32 and np.isfinite(commands).all()
    np.testing.assert_array_equal(commands[:frames], base_commands)
    assert not commands[:, 1:].any()  # Palm-normal commands.
    by_clip = {name: commands[a:b, 0] for name, a, b in zip(library.names, library.starts, library.ends, strict=True)}
    assert not by_clip["synth_hold_cradle"].any()
    assert (by_clip["synth_palm_spin_cw"] < 0).all() and (by_clip["synth_palm_spin_ccw_fast_u"] > 0).all()
    reversal = by_clip["chain_synth_palm_spin_ccw_fast_u__synth_palm_spin_cw"]
    assert reversal[0] > 0 > reversal[-1] and (reversal == 0).any()


class _StubSimulator:
    """Minimal pure-Torch Simulator for Collector continuation and pre-reset terminal capture."""

    def __init__(self, template, library, drop_on_step: dict[int, int]):
        import torch

        n = len(template.joint_pos)
        self.num_envs, self.total_steps, self._template, self._library, self._start, self.state = (
            n, 0, template, library, None, None,
        )
        self.encoder_bias = torch.zeros((n, hand.NUM_ACTIVE))
        self.pen_radius, self.pen_half_length = torch.full((n,), 0.008), torch.full((n,), 0.115)
        self.drop_on_step, self.resets = drop_on_step, []
        self.ep_step = np.zeros(n, dtype=int)
        self.student_obs = torch.zeros((n, BLIND_ACTOR_DIM))
        self.critic_obs = torch.zeros((n, blind.BLIND_CRITIC_OBS_DIM))

    def _build_state(self, *, dropped_row: int | None = None):
        from dataclasses import fields
        import torch
        from allex_pen_spin.backends.mjlab_env.reactive_torch_task import TorchBlindState

        n, start = self.num_envs, self._start
        ref = self._library.reference(np.zeros(n, dtype=int), self.ep_step)
        vals = {
            f.name: torch.as_tensor(getattr(self._template, f.name), dtype=torch.float32).clone()
            for f in fields(self._template) if getattr(self._template, f.name) is not None and f.name != "target_spin_dir"
        }
        vals |= {
            "joint_pos": torch.as_tensor(ref.joint_pos, dtype=torch.float32).clone(),
            "joint_target": torch.as_tensor(ref.joint_pos, dtype=torch.float32).clone(),
            "passive_joint_pos": start["passive_joint_pos"].clone(),
            "pen_pos_palm": torch.as_tensor(ref.pen_pos_palm, dtype=torch.float32).clone(),
            "pen_axis_palm": torch.as_tensor(ref.pen_axis_palm, dtype=torch.float32).clone(),
            "pen_quat_palm": torch.as_tensor(ref.pen_quat_palm, dtype=torch.float32).clone(),
            "omega_cmd_palm": start["omega_cmd_palm"].clone(),
            "pen_omega_ema_palm": torch.tensor([[2.0, 0.0, 0.0]]).repeat(n, 1),
            "disturbance_wrench_palm": torch.zeros((n, 6)), "is_vanished": torch.zeros(n, dtype=torch.bool),
            "hand_link_contact_force": torch.ones((n, hand.NUM_HAND_CONTACT_LINKS)),
        }
        if dropped_row is not None:
            vals["pen_pos_palm"][dropped_row, 2] = -0.5
        return TorchBlindState(**vals)

    def reset(self, env_ids, start):
        self.resets.append((self.total_steps, env_ids.tolist()))
        self._start = {k: v.clone() for k, v in start.items()} if self._start is None else self._start
        for k, v in start.items():
            self._start[k][env_ids] = v
        self.ep_step[env_ids.cpu().numpy()] = 0
        self.state = self._build_state()
        tag = float(1000 + len(self.resets))
        self.student_obs[env_ids], self.critic_obs[env_ids] = tag, -tag

    def set_command(self, env_ids, omega_cmd):
        self.state.omega_cmd_palm[env_ids] = omega_cmd

    def step(self, _action):
        import torch

        self.total_steps += 1
        self.ep_step += 1
        self.state = self._build_state(dropped_row=self.drop_on_step.get(self.total_steps))
        self.student_obs[:], self.critic_obs[:] = float(self.total_steps), -float(self.total_steps)
        return torch.full((self.num_envs,), 0.25)


def test_dagger_history_continuation_and_terminal_capture(library, blind_state):
    from types import SimpleNamespace

    import jax.numpy as jnp
    import torch
    import train_blind_dagger as dag
    from allex_pen_spin.backends.mjlab_env.torch_task import TorchTask
    from allex_pen_spin.core import task_spec

    steps, envs = 45, 2
    frames = np.arange(steps * envs * 60, dtype=np.float32).reshape(steps, envs, 60)
    extras = np.arange(steps * envs * 81, dtype=np.float32).reshape(steps, envs, 81)
    starts = np.zeros((steps, envs), dtype=np.int32)
    starts[20:, 1] = 20
    chunk = dag.Chunk(frames, extras, starts, np.zeros((steps, envs, 15), np.float32), np.zeros((steps, envs, 23), np.float32))
    ring = blind.ProprioHistoryBuffer(envs, blind.BlindHistorySpec())
    ring.reset(initial_frame=frames[0])
    for t in range(steps):
        if t > 0:
            ring.push(frames[t])
            if t == 20:
                ring.reset(env_ids=[1], initial_frame=frames[t, 1:2])
        expected = np.concatenate((ring.read_flat(), extras[t]), axis=1)
        np.testing.assert_array_equal(np.asarray(dag.stack_observation(chunk, jnp.array([t, t]), jnp.array([0, 1]), 32)), expected)

    teacher = SimpleNamespace(
        task=TorchTask(task_spec.DEFAULT_TASK, "cpu"),
        reset=lambda *_a, **_k: None,
        settle=lambda *_a, **_k: None,
        joint_target=lambda _s, _r, following, **_k: following.clone(),
    )
    sim = _StubSimulator(blind_state(2), library, {4: 0})
    collector = dag.Collector(
        sim, library, teacher, dag.ActionInverse(blind.DEFAULT_BLIND_TASK.action, "cpu"),
        commands=np.tile([2.0, 0.0, 0.0], (library.num_clips, 1)),
        rest_start_prob=0.0, ready_start_prob=0.0, device="cpu",
    )
    collector.sampler.sample = lambda count: (torch.zeros(count, dtype=torch.long), torch.zeros(count, dtype=torch.long))
    stats = dag.ObsStatistics(BLIND_ACTOR_DIM, "cpu")
    rlpd = dag.RLPDDatasetBuffer(2, BLIND_ACTOR_DIM, blind.BLIND_CRITIC_OBS_DIM, max_transitions=100)
    c1, _ = collector.collect(3, 1.0, None, stats, rlpd_buffer=rlpd)
    mid_clip, mid_step = int(collector.clip_ids[1]), int(collector.time_steps[1])
    c2, _ = collector.collect(3, 1.0, None, stats, rlpd_buffer=rlpd)

    assert int(collector.clip_ids[1]) == mid_clip and int(collector.time_steps[1]) == mid_step + 3
    assert int(c1.starts[-1, 1]) == int(c2.starts[0, 1]) == 0
    assert any(step == 4 and rows == [0] for step, rows in sim.resets)
    dropped_ep = rlpd._strata["high_beta"][0]
    assert dropped_ep.length == 4 and bool(dropped_ep.terminated[-1]) and not bool(dropped_ep.truncated[-1])
    assert float(dropped_ep.actor_seq[-1, 0]) == 4.0 and float(dropped_ep.critic_seq[-1, 0]) == -4.0


def test_rlpd_buffer_bellman_continuity_strata_and_offline_loader(tmp_path):
    import train_blind_dagger as dag
    from jaxbl.core.offline_data import load_offline_dataset

    actor_dim, critic_dim = 12, 8
    buf, counter = dag.RLPDDatasetBuffer(2, actor_dim, critic_dim, max_transitions=18), np.zeros(2, dtype=np.float32)
    schedule = [
        *[(1.0, (False, False), (False, False))] * 3,
        (1.0, (True, False), (False, False)),
        *[(0.2, (False, False), (False, False))] * 3,
        (0.2, (False, True), (False, False)),
        *[(0.0, (False, False), (False, False))] * 4,
    ]
    for beta, term, trunc in schedule:
        obs_a, obs_c = np.repeat(counter[:, None], actor_dim, axis=1), -np.repeat(counter[:, None], critic_dim, axis=1)
        buf.add_step(
            actor_obs=obs_a, critic_obs=obs_c, actions=np.full((2, 15), 0.25, np.float32),
            rewards=np.ones(2, np.float32), next_actor_obs=obs_a + 1.0, next_critic_obs=obs_c - 1.0,
            terminated=np.array(term), truncated=np.array(trunc), beta=beta,
        )
        counter += np.where(np.array(term) | np.array(trunc), 100.0, 1.0)

    out = tmp_path / "rlpd_export.npz"
    summary = buf.save(out, metadata={"source": "unit_test"})
    assert 0 < summary["num_transitions"] <= 18 and all(summary["strata_transitions"][s] > 0 for s in buf.STRATA)

    data = np.load(out, allow_pickle=False)
    term, trunc = data["terminated"], data["truncated"]
    assert not (term & trunc).any() and bool(term[-1] or trunc[-1])
    interior = np.flatnonzero(~(term | trunc))
    assert len(interior) > 0
    np.testing.assert_array_equal(data["next_actor_obs"][interior], data["actor_obs"][interior + 1])
    np.testing.assert_array_equal(data["next_critic_obs"][interior], data["critic_obs"][interior + 1])
    loaded = load_offline_dataset(out, {"actor_obs": (actor_dim,), "critic_obs": (critic_dim,)}, 15)
    assert len(loaded.rewards) == summary["num_transitions"] and np.isfinite(loaded.rewards).all()


def test_dagger_export_excludes_auxiliary_head_and_matches_inference(tmp_path):
    import torch
    import train_blind_dagger as dag
    from allex_pen_spin.viz.eval_policy import load_flashsac_policy

    trainer = dag.StudentTrainer(
        obs_dim=72, history=1, hidden=(4,), capacity=(4, 2), batch_size=2,
        total_updates=2, critic_obs_dim=16, aux_loss_weight=0.2, seed=0,
    )
    rng = np.random.default_rng(0)
    aux_before = np.array(trainer._state[1]["kernel"], copy=True)
    trainer.append(dag.Chunk(
        rng.normal(size=(4, 2, 60)).astype(np.float32), rng.normal(size=(4, 2, 12)).astype(np.float32),
        np.zeros((4, 2), np.int32), rng.uniform(-0.5, 0.5, (4, 2, 15)).astype(np.float32),
        rng.uniform(0.0, 1.0, (4, 2, 23)).astype(np.float32),
    ))
    fit = trainer.fit(1, None)
    assert np.isfinite(fit.loss) and fit.aux_loss > 0
    assert not np.array_equal(aux_before, np.asarray(trainer._state[1]["kernel"]))

    out, model_dict = tmp_path / "student", trainer.network.to_model_dict()
    dag.save_student(
        out, dag.checkpoint_state(trainer, None),
        {"models": {"actor_model": model_dict, "critic_model": model_dict}, "arguments": {"algo": "FlashSAC", "obs_rms_norm": False}},
    )

    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield str(k)
                yield from keys(v)

    assert set(trainer.variables["params"]["act"]) == {"Encoder_0", "mean", "std"}
    assert not [k for k in keys(trainer.variables) if "aux" in k.lower()]
    with (out / "params" / "tree.pkl").open("rb") as handle:
        assert not [k for k in keys(pickle.load(handle).params.policy_params) if "aux" in k.lower()]

    sample = rng.normal(size=(72,)).astype(np.float32)
    act_np = load_flashsac_policy(out, backend="numpy")({"actor": sample})
    act_torch = dag.TorchActor.load(out, "cpu")(torch.as_tensor(sample)[None])[0].numpy()
    assert act_np.shape == (15,) and np.isfinite(act_np).all() and np.abs(act_np).max() <= 1.0
    np.testing.assert_allclose(act_np, act_torch, atol=1e-5)


@pytest.mark.slow
@pytest.mark.training
def test_cpu_flashsac_checkpoint_roundtrip_and_numpy_flax_parity(tmp_path):
    from jaxbl.FlashSAC.flashsac import FlashSAC

    from allex_pen_spin.training import (
        AllexEnvAdapter, FileCheckpointStore, FlashSACNetworkConfig, build_run_metadata,
        make_allex_replay_factory, make_flashsac_model_builder, make_logger_factory,
        make_optimizer_factory, make_progress_factory,
    )
    from allex_pen_spin.viz.eval_policy import load_flashsac_policy, resolve_checkpoint_paths

    adapter = AllexEnvAdapter(
        "Counter-v0", backend="gymnasium", device="cpu", jax_arrays=False, auto_register=False,
        env_factory=lambda _s: _CounterEnv(horizon=3, actor_dim=8, critic_dim=12, action_dim=4),
    )
    cfg = FlashSACNetworkConfig(blocks=(8,), activation="relu", compute_dtype="float32")
    agent = FlashSAC(
        env_builder=adapter,
        model_builder_maker=make_flashsac_model_builder(actor_blocks=(8,), critic_blocks=(8,), compute_dtype="float32"),
        num_workers=2, eval_eps=2, gamma=0.99, learning_rate=3e-4, learning_rate_end=1e-4, lr_transition_steps=4,
        buffer_size=64, train_freq=2, gradient_steps=2, max_updates_per_chunk=2, batch_size=4, n_step=1,
        learning_starts=4, n_atoms=11, log_interval=4, log_dir=str(tmp_path),
        policy_kwargs={"actor_model": cfg, "critic_model": cfg, "compute_dtype": "float32"}, seed=0,
        optimizer_factory=make_optimizer_factory("adam"), replay_factory=make_allex_replay_factory(),
        checkpoint_store=FileCheckpointStore(), memory_backend="cpu",
    )
    try:
        agent.learn(
            total_timesteps=12, log_interval=4, experiment_name="smoke", run_name="cpu_roundtrip", eval_num=1,
            logger_factory=make_logger_factory(
                exact_dir=True,
                run_metadata=lambda _a: build_run_metadata(
                    command=["pytest"], arguments={"algo": "FlashSAC", "obs_rms_norm": False},
                    actor_model=cfg.to_model_dict(), critic_model=cfg.to_model_dict(),
                    training_env_info=adapter.last_env_info or {},
                ),
            ),
            progress_factory=make_progress_factory(enabled=False), save_eval_checkpoint=True,
        )
    finally:
        agent._close_envs_quietly()

    params_dir, run_json = resolve_checkpoint_paths(tmp_path)
    assert params_dir == tmp_path / "params" and run_json == tmp_path / "run.json"
    assert resolve_checkpoint_paths(params_dir) == (params_dir, run_json)
    assert int(FileCheckpointStore().restore(tmp_path).train_steps_count) > 0

    np_pol, flax_pol = load_flashsac_policy(tmp_path, backend="numpy"), load_flashsac_policy(tmp_path, backend="flax")
    rng = np.random.default_rng(42)
    for _ in range(4):
        obs = {"actor": rng.normal(size=(8,)).astype(np.float32), "critic": np.zeros(12, np.float32)}
        a_np, a_flax = np_pol(obs), flax_pol(obs)
        assert a_np.shape == (4,) and np.isfinite(a_np).all()
        np.testing.assert_allclose(a_np, a_flax, atol=1e-5)


@pytest.mark.slow
@pytest.mark.training
def test_cli_phase_all_dry_run_subprocess(tmp_path):
    root = tmp_path / "pipeline_root"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"}
    proc = subprocess.run(
        [sys.executable, str(paths.REPO_ROOT / "scripts" / "train_pipeline.py"),
         "--phase", "all", "--out", str(root), "--dry-run", "--json"],
        capture_output=True, text=True, env=env, check=True,
    )
    payload = json.loads(proc.stdout[proc.stdout.index("[\n") :])
    assert [row["name"] for row in payload] == list(NOMINAL_PHASES)
    mimic, synth, dagger, foundation, mastery = payload
    assert all(row["dry_run"] and Path(row["out"]).parent == root for row in payload)
    assert synth["recipe"]["init_params"] == mimic["out"] and dagger["teacher"] == synth["out"]
    assert foundation["recipe"]["init_actor_params"] == str(Path(dagger["out"]) / "last")
    assert foundation["recipe"]["offline_data"] == mastery["recipe"]["offline_data"] == dagger["save_rlpd_dataset"]
    assert mastery["recipe"]["init_params"] == foundation["out"]
