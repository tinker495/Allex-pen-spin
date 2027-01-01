"""Physical resistance, transition accounting and presentation of the paired evaluation."""

import json
import re
from contextlib import closing
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.dr_spec import DR_SPEC_PRESETS, sample_dr_params


@pytest.fixture(scope="module")
def suite():
    import eval_backdrivability_head_to_head

    return eval_backdrivability_head_to_head


def zero_policy(obs):
    assert obs["actor"].shape == (801,)
    return np.zeros(hand.NUM_ACTIVE, np.float32)


def clean(strings):
    forbidden = r"cradle|\bv[1-6]\b|non[_]dr|_clean|runs/|blind_|allex_|geared_|\.mp4|\.png"
    assert strings
    assert not [s for s in strings if re.search(forbidden, s, re.I)]


@pytest.mark.parametrize("key,preset,kp,kv,friction,damping", [
    ("allex_nominal", "nominal", 1, 1, 1, 0),
    ("geared_nominal", "geared_nominal", 1, 1, 8, 0.08),
    ("allex_low_grip", "allex_low_grip", 0.1, 0.2, 1, 0),
    ("geared_low_grip", "geared_low_grip", 0.1, 0.2, 8, 0.08),
])
@pytest.mark.sim
def test_hardware(suite, key, preset, kp, kv, friction, damping):
    assert suite.ARMS[key].preset == preset
    spec = DR_SPEC_PRESETS[preset]
    assert spec.enabled == (preset != "nominal")
    assert not spec.enable_vanish_reappear and not spec.disturbance.enabled
    expected = dict(kp_scale=kp, kv_scale=kv, frictionloss_scale=friction, joint_damping=damping,
                    armature_scale=1, encoder_bias_rad=0)
    a, b = [sample_dr_params(spec, 5, np.random.default_rng(seed)) for seed in (42, 765)]
    for field, array in vars(a).items():
        np.testing.assert_array_equal(array, getattr(b, field))
        np.testing.assert_array_equal(array, np.broadcast_to(array[0], array.shape))
        if field in expected:
            assert getattr(spec, field) == (expected[field],) * 2
            np.testing.assert_allclose(array, expected[field])
        else:
            assert getattr(spec, field) == getattr(DR_SPEC_PRESETS["nominal"], field)
    with closing(suite.make_env(key, steps=1000)) as env:
        model = env.model
        dofs = [model.joint(name).dofadr[0] for name in hand.ACTIVE_JOINT_NAMES]
        for seed in (3, 77):
            env.reset(seed=seed)
            assert env.obs_noise and env.fixed_omega_cmd is None
            assert env.task_spec.timing.max_episode_steps >= 1000
            np.testing.assert_allclose(model.dof_armature[dofs], hand.ARMATURE, rtol=1e-6)
            np.testing.assert_allclose(model.dof_frictionloss[dofs], hand.FRICTIONLOSS * friction, rtol=1e-6)
            np.testing.assert_allclose(model.dof_damping[dofs], damping)
            np.testing.assert_allclose(model.actuator_gainprm[env._actuators, 0], hand.KP * kp)
            np.testing.assert_allclose(model.actuator_biasprm[env._actuators, 1], -hand.KP * kp)
            np.testing.assert_allclose(model.actuator_biasprm[env._actuators, 2], -hand.KV * kv)
            np.testing.assert_array_equal(env._episode.dr.encoder_bias_rad, 0)


@pytest.mark.sim
def test_geared_finger_coasts_less_with_drive_and_contacts_disabled(suite):
    def coast(key):
        with closing(suite.make_env(key, steps=10, play=True)) as env:
            env.reset(seed=0)
            model, data = env.model, env.data
            model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_ACTUATION
            model.opt.gravity[:] = 0
            dof = model.joint(hand.ACTIVE_JOINT_NAMES[5]).dofadr[0]
            data.qvel[:] = 0
            data.qvel[dof] = 2
            mujoco.mj_step(model, data, 10)
            return abs(data.qvel[dof])

    assert coast("geared_low_grip") < 0.9 * coast("allex_low_grip")


def test_motor_units_and_contact_sums(suite):
    state = SimpleNamespace(
        hand_link_contact_force=np.array([[2., 1., 4., 8.]]), fingertip_contact_force=np.array([[1., 4.]]),
        actuator_torque=-0.25 * hand.EFFORT_LIMIT[None], joint_vel=-0.5 * hand.VELOCITY_LIMIT[None],
        joint_target=np.zeros((1, 15)), joint_pos=np.full((1, 15), np.pi / 6),
    )
    sample = suite.telemetry(state)
    assert sample == pytest.approx({
        "total_contact_force_n": 15, "link_contact_force_n": 8, "fingertip_force_n": 5,
        "torque_load_pct": 25, "mech_power_w": (hand.EFFORT_LIMIT @ hand.VELOCITY_LIMIT) / 8,
        "joint_tracking_err_deg": 30, "joint_vel_ratio": 0.5,
    })


class SwitchingEnv:
    """Each transition reports a signed rate, then exposes the *next* command."""

    def __init__(self, commands, rates, force):
        self.schedule = commands
        self.rates = rates
        self._episode = SimpleNamespace(state={"total_contact_force_n": force})
        self.task_spec = SimpleNamespace(timing=SimpleNamespace(control_dt=0.02))
        self.commands = SimpleNamespace(bridges_completed=[0])
        self.max_step_reward = 1

    def reset(self, *, seed):
        self.omega_cmd_palm = [self.schedule[0], 0., 0.]
        self.index = 0
        return {}, {}

    def step(self, action):
        rate = self.rates[self.index]
        self.index += 1
        self.omega_cmd_palm[0] = self.schedule[self.index]
        return {}, 0., False, False, {"spin_rate_along_cmd": rate}


def test_spin_uses_command_before_step_and_excludes_hold(suite, monkeypatch):
    monkeypatch.setattr(suite, "telemetry", lambda state: state)
    env = SwitchingEnv([2, 0, -2, 2], [3, 99, -1], 0)
    row = suite.rollout(lambda obs: None, env, steps=3, seed=0)
    assert (row["ccw_steps"], row["cw_steps"], row["spinning_steps"]) == (1, 1, 2)
    assert row["ccw_spin_rate"] == 3 and row["cw_spin_rate"] == -1
    assert row["spin_rate_while_spinning"] == 1
    assert row["net_rev"] == pytest.approx(2 * 0.02 / (2 * np.pi))


def test_force_and_spin_are_pooled_by_live_steps(suite, monkeypatch):
    monkeypatch.setattr(suite, "telemetry", lambda state: state)
    samples, rows = [], []
    for steps, force, rate in [(1, 100., 2.), (9, 0., 1.)]:
        env = SwitchingEnv([2] * (steps+1), [rate] * steps, force)
        rows.append(suite.rollout(lambda obs: None, env, steps=steps, seed=0, pool=samples))
    result = suite.summarize(rows, samples)
    assert result["mean_total_contact_force_n"] == 10
    assert result["p95_total_contact_force_n"] == pytest.approx(np.percentile([100] + [0]*9, 95))
    assert result["ccw_spin_rate"] == result["spin_rate_while_spinning"] == 1.1
    assert result["cw_spin_rate"] is None
    json.dumps(result, allow_nan=False)


def test_hold_only_metrics_are_json_safe(suite, monkeypatch):
    monkeypatch.setattr(suite, "telemetry", lambda state: state)
    samples = []
    row = suite.rollout(lambda obs: None, SwitchingEnv([0, 0], [4], 5), steps=1, seed=0, pool=samples)
    result = suite.summarize([row], samples)
    assert result["mean_net_rev"] == 0
    for key in ("ccw_spin_rate", "cw_spin_rate", "spin_rate_while_spinning"):
        assert row[key] is result[key] is None
    json.dumps(result, allow_nan=False)


def test_public_labels_and_force_thresholds(suite):
    clean([text for arm in suite.ARMS.values() for text in (arm.short, arm.label)])
    assert [suite.force_color(v) for v in (14.9, 15, 40, 40.1)] == [
        suite.GREEN, suite.AMBER, suite.AMBER, suite.RED]


def test_default_and_explicit_checkpoints(suite):
    assert {k: str(p) for k, p in suite.parse_args([]).checkpoints.items()} == {
        "allex_low_grip": "runs/blind_allex_low_grip",
        "geared_low_grip": "runs/blind_geared_low_grip",
        "allex_nominal": "runs/blind_rlpd/best",
        "geared_nominal": "runs/blind_geared_nominal",
    }
    explicit = suite.parse_args(["--checkpoints", "allex_nominal=custom"])
    assert explicit.checkpoints == {"allex_nominal": suite.Path("custom")}


def test_cli_and_missing_checkpoint(suite, tmp_path, capsys):
    args = suite.parse_args([])
    assert (args.episodes, args.steps, args.cross_episodes, args.endurance_steps, args.endurance_seeds) == (
        20, 400, 10, 1000, 5)
    assert list(args.checkpoints) == list(suite.ARMS)
    suite.main(["--only-present", "--checkpoints", f"allex_nominal={tmp_path}"])
    assert "No complete checkpoints" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        suite.parse_args(["--checkpoints", "bad=path"])


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("suffix", ["", "/params"])
def test_saved_report_paths_are_relative_and_keep_symlinks(suite, tmp_path, monkeypatch, absolute, suffix):
    repo = tmp_path / "repo"
    params = repo / "runs/physical_target/best/params"
    params.mkdir(parents=True)
    for file in (params / "arrays.npy", params / "tree.pkl", params.parent / "run.json"):
        file.touch()
    (repo / "runs/blind_rlpd").symlink_to("physical_target")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(suite, "REPO_ROOT", repo)
    # The real loader reports resolved absolute paths.
    monkeypatch.setattr(suite, "load_flashsac_policy", lambda path: SimpleNamespace(metadata={
        "params_dir": str(path), "run_json": str(path.parent / "run.json"), "train_steps_count": 0}))
    monkeypatch.setattr(suite, "hardware_bench", lambda key: {
        "mean_deadband_deg": 0, "step_lag_ms": None, "peak_velocity_rad_s": 0, "pen_deflection_mrad": 0})
    monkeypatch.setattr(suite, "evaluate", lambda *_: {"matched": {}, "endurance": {}, "cross": {}})
    monkeypatch.setattr(suite, "plot_summary", lambda *_: None)
    monkeypatch.setattr(suite, "record_video", lambda *_, **__: {})

    checkpoint = "runs/blind_rlpd/best" + suffix
    suite.main(["--checkpoints", f"allex_nominal={repo / checkpoint if absolute else checkpoint}"])

    out = repo / "runs/backdrivability_head_to_head"
    saved = (out / "results.json").read_text()
    metadata = json.loads(saved)["checkpoints"]["allex_nominal"]
    assert metadata["params_dir"] == "runs/blind_rlpd/best/params"
    assert metadata["run_json"] == "runs/blind_rlpd/best/run.json"
    for text in (saved, (out / "report.md").read_text()):
        assert str(tmp_path) not in text and "physical_target" not in text
    assert suite.report_path(tmp_path / "elsewhere") == str(tmp_path / "elsewhere")


@pytest.mark.slow
@pytest.mark.sim
def test_cross_hardware_endurance_and_paired_bench(suite):
    bench = {k: suite.hardware_bench(k) for k in suite.ARMS}
    for k, record in bench.items():
        assert record == suite.hardware_bench(k)
        assert 0 < record["step_lag_ms"] <= 250
        assert record["peak_velocity_rad_s"] > 0 and record["pen_deflection_mrad"] > 0
    assert bench["geared_low_grip"]["mean_deadband_deg"] == pytest.approx(
        8 * bench["allex_low_grip"]["mean_deadband_deg"])
    args = suite.parse_args(["--episodes", "1", "--steps", "3", "--cross-episodes", "1",
                             "--endurance-seeds", "1", "--endurance-steps", "5", "--workers", "2"])
    key = "allex_low_grip"
    result = suite.evaluate({key: zero_policy}, args)
    assert set(result["cross"][key]) == set(suite.ARMS)
    assert result["cross"][key][key] == result["matched"][key]
    assert result["endurance"][key]["horizon"] == 5
    result["checkpoints"] = {key: {"train_steps_count": 0}}
    result["bench"] = {key: suite.hardware_bench(key)}
    report = suite.markdown(result)
    assert "zero training steps" in report and "Transfer" in report
    assert all(arm.short in report for arm in suite.ARMS.values())
    assert suite.ARMS[key].hardware()["kp_scale"] == 0.1


@pytest.mark.slow
@pytest.mark.sim
@pytest.mark.render
def test_comparison_plot_and_synchronized_video(suite, tmp_path, monkeypatch):
    import imageio.v2 as imageio
    from matplotlib.text import Text
    from PIL import Image, ImageDraw

    matched = {k: suite.evaluate_episodes(zero_policy, k, episodes=1, steps=10) for k in suite.ARMS}
    for cell in matched.values():
        row, = cell["rows"]
        assert 0 < row["steps"] == cell["mean_steps"] <= 10
        assert cell["survival_rate"] == float(row["survived"])
        assert cell["ends"] == {row["end"]: 1}
        assert cell["drops"] == int(row["end"] in suite.hub.DROPS)
        assert row["spinning_steps"] == row["cw_steps"] + row["ccw_steps"]
        assert cell["mean_total_contact_force_n"] >= cell["mean_fingertip_force_n"] >= 0
        assert 0 <= cell["mean_torque_load_pct"] <= 100
        assert cell["mean_mech_power_w"] >= 0
        json.dumps(cell, allow_nan=False)

    labels = []
    save = suite.save_png

    def inspect(fig, path):
        labels.extend(t.get_text() for t in fig.findobj(Text))
        save(fig, path)

    monkeypatch.setattr(suite, "save_png", inspect)
    plot = tmp_path / "comparison.png"
    suite.plot_summary({"matched": matched, "cross": {k: matched for k in matched}}, plot)
    with Image.open(plot) as image:
        assert image.format == "PNG" and image.width > 3000
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.1)
        image.verify()
    assert all(arm.label in labels for arm in suite.ARMS.values())
    clean(labels)
    count = 2
    strings = []
    original = ImageDraw.ImageDraw.text

    def capture(draw, xy, text, *args, **kwargs):
        strings.append(text)
        return original(draw, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", capture)
    path, sheet = tmp_path / "comparison.mp4", tmp_path / "cradle.png"
    policies = {k: zero_policy for k in list(suite.ARMS)[:count]}
    summary = suite.record_video(policies, path, sheet, steps=30)
    assert all(r["requests"][0] == {"step": 10, "target_rad_s": -2.5} for r in summary.values())
    assert all(suite.ARMS[k].short in strings for k in policies)
    assert {"SPIN CCW", "HOLD", "GRIP FORCE", "TORQUE", "NET REV", "SPIN"} <= set(strings)
    clean(strings)
    with imageio.get_reader(str(path)) as reader:
        meta = reader.get_meta_data()
        assert meta["codec"] == "h264" and meta["fps"] == 25
        assert reader.count_frames() == 15
        first, last = reader.get_data(0), reader.get_data(14)
        assert not np.array_equal(first, last)
        assert first.shape == (52 + (count // 2) * (suite.TILE_H + 8) - 8, 2 * suite.TILE_W + 8, 3)
    with Image.open(sheet) as image:
        assert image.format == "PNG"
        assert image.size == (4 * (first.shape[1] // 2), 2 * (first.shape[0] // 2))
        image.verify()
