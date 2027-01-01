"""Compiled hand geometry, recorded motion, and Gym's public episode contract."""

import json
import xml.etree.ElementTree as ET
from contextlib import closing

import gymnasium as gym
import mujoco
import numpy as np
import pytest

from allex_pen_spin import paths
from allex_pen_spin.assets.builder import VISUAL_ONLY_LINKS, build_all
from allex_pen_spin.backends import gym_env
from allex_pen_spin.backends.gym_env.resources import MULTI_AXIS_CLIPS, ensure_assets, load_library
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.motion import PenSpinMotionLibrary
from allex_pen_spin.core.pen import NOMINAL_PEN
from allex_pen_spin.core.start_states import ACTION_ARRAYS, VELOCITIES, ARRAYS, StartStates, evaluation_start

MIMIC = "AllexPenSpin-MultiAxis-Gym-v0"
BLIND = "AllexPenSpin-BlindCradleHub-Gym-v0"


@pytest.fixture(scope="module")
def scene():
    return mujoco.MjModel.from_xml_path(str(ensure_assets().pen_scene_mjcf))


def check_topology(model, mode):
    assert (model.nu, model.neq) == (15, 5)
    assert tuple(model.joint(i).name for i in range(20)) == hand.JOINT_NAMES
    assert tuple(model.actuator(i).name for i in range(15)) == hand.ACTUATOR_NAMES
    assert tuple(model.joint(i).name for i in model.actuator_trnid[:, 0]) == hand.ACTIVE_JOINT_NAMES
    assert (model.eq_type == mujoco.mjtEq.mjEQ_JOINT).all()
    assert tuple(model.joint(i).name for i in model.eq_obj1id) == hand.PASSIVE_JOINT_NAMES
    parents = tuple(hand.ACTIVE_JOINT_NAMES[i] for i in hand.COUPLING_PARENT)
    assert tuple(model.joint(i).name for i in model.eq_obj2id) == parents
    np.testing.assert_allclose(model.eq_data[:, :5], hand.COUPLING_POLYCOEF[mode], atol=1e-9)
    limits = model.jnt_range[list(hand.ACTIVE_IN_FULL)]
    np.testing.assert_allclose(limits, np.column_stack([hand.JOINT_LOWER, hand.JOINT_UPPER]), atol=1e-6)


@pytest.mark.sim
def test_nominal_pen_scene(scene):
    check_topology(scene, "quartic")
    assert scene.njnt == 21 and scene.joint(20).name == "pen_freejoint"
    assert scene.jnt_type[20] == mujoco.mjtJoint.mjJNT_FREE
    geom, body = scene.geom("pen_shaft"), scene.body("pen")
    np.testing.assert_allclose(geom.size[:2], (0.008, 0.115))
    assert body.mass[0] == pytest.approx(0.035)
    np.testing.assert_allclose(sorted(body.inertia), sorted(NOMINAL_PEN.diagonal_inertia), rtol=1e-6)


@pytest.mark.sim
def test_contact_bits(scene):
    model = scene

    def collide(a, b):
        return bool(model.geom_contype[a] & model.geom_conaffinity[b] or model.geom_contype[b] & model.geom_conaffinity[a])

    pen, floor = model.geom("pen_shaft").id, model.geom("floor").id
    links = {g: model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)}
    solid = [g for g, link in links.items() if link.startswith("R_") and model.geom_contype[g]]
    assert not {links[g] for g in solid} & set(VISUAL_ONLY_LINKS)
    assert {hand.PALM_LINK_NAME, *(f"R_{finger}_Distal_Link" for finger in hand.FINGERS)} <= {links[g] for g in solid}
    assert all(collide(g, pen) and collide(g, solid[0]) and not collide(g, floor) for g in solid)
    assert collide(pen, floor)
    others = set(range(model.ngeom)) - {*solid, pen, floor}
    assert not any(collide(g, other) for g in others for other in (pen, floor, solid[0]))



@pytest.mark.sim
def test_fk_against_compiled_sites_and_site_velocities(scene):
    rng = np.random.default_rng(42)
    poses = np.vstack([
        hand.DEFAULT_JOINT_POS, hand.JOINT_LOWER, hand.JOINT_UPPER,
        rng.uniform(hand.JOINT_LOWER, hand.JOINT_UPPER, (8, 15)),
    ])
    speeds = rng.uniform(-hand.VELOCITY_LIMIT, hand.VELOCITY_LIMIT, poses.shape)
    positions, velocities = hand.fingertip_fk_and_vel_palm(poses, speeds)
    data = mujoco.MjData(scene)
    spatial = np.empty(6)
    for row, (q, v) in enumerate(zip(poses, speeds, strict=True)):
        data.qpos[:20] = hand.expand_joints(q)
        data.qvel[list(hand.ACTIVE_IN_FULL)] = v
        data.qvel[list(hand.PASSIVE_IN_FULL)] = hand.coupled_joint_gradient(q) * v[list(hand.COUPLING_PARENT)]
        mujoco.mj_forward(scene, data)
        palm = data.site(hand.PALM_SITE_NAME)
        rotation = palm.xmat.reshape(3, 3)
        for finger, name in enumerate(hand.FINGERTIP_NAMES):
            tip = data.site(name)
            mujoco.mj_objectVelocity(scene, data, mujoco.mjtObj.mjOBJ_SITE, tip.id, spatial, 0)
            np.testing.assert_allclose(positions[row, finger], (tip.xpos - palm.xpos) @ rotation, atol=1e-6)
            np.testing.assert_allclose(velocities[row, finger], spatial[3:] @ rotation, atol=1e-6)


@pytest.mark.slow
@pytest.mark.sim
@pytest.mark.parametrize("mode", ["quartic", "linear"])
def test_full_asset_build_in_empty_directory(tmp_path, mode):
    built = build_all(tmp_path, coupling_mode=mode)
    for model_path in (built.hand_mjcf, built.pen_scene_mjcf):
        check_topology(mujoco.MjModel.from_xml_path(str(model_path)), mode)
    root = ET.parse(built.hand_urdf).getroot()
    mimics = {joint.get("name"): joint.find("mimic") for joint in root.findall("joint[mimic]")}
    assert set(mimics) == set(hand.PASSIVE_JOINT_NAMES)
    for index, name in enumerate(hand.PASSIVE_JOINT_NAMES):
        assert mimics[name].get("joint") == hand.ACTIVE_JOINT_NAMES[hand.COUPLING_PARENT[index]]
        assert float(mimics[name].get("multiplier")) == pytest.approx(hand.COUPLING_POLYCOEF["linear"][index][1])


def test_curated_motion_matches_the_hand(library):
    assert library.names == MULTI_AXIS_CLIPS and len(library.names) == 12
    assert library.dt == 0.02
    arrays = library.arrays
    q = arrays["joint_pos"].astype(float)
    assert (q >= hand.JOINT_LOWER - 1e-6).all() and (q <= hand.JOINT_UPPER + 1e-6).all()
    np.testing.assert_allclose(arrays["passive_joint_pos"], hand.eval_coupled_joints(q), atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(arrays["pen_quat_palm"], axis=1), 1, atol=1e-6)
    clips = np.arange(library.num_clips)
    last = library.reference(clips, library.lengths - 1)
    np.testing.assert_array_equal(last.future10_pen_pos_palm, arrays["pen_pos_palm"][library.ends - 1])


def test_corrupt_clip_is_rejected(tmp_path):
    index = json.loads((paths.CLIP_DIR / "index.json").read_text())
    index["clips"] = index["clips"][:1]
    (tmp_path / "index.json").write_text(json.dumps(index))
    payload = bytearray((paths.CLIP_DIR / index["clips"][0]["file"]).read_bytes())
    payload[len(payload) // 2] ^= 1
    (tmp_path / index["clips"][0]["file"]).write_bytes(payload)
    with pytest.raises(ValueError, match="SHA-256"):
        PenSpinMotionLibrary.load(tmp_path)

def recording(library, frames, seed=0):
    """Random states for ``(clip, step)`` pairs."""
    clip, step = np.array(frames).T
    rng = np.random.default_rng(seed)
    return clip, step, {name: rng.normal(size=(len(clip), width)).astype(np.float32) for name, width in ARRAYS.items()}


def test_starts_without_a_recording_are_the_poses_of_the_clips(library):
    states = StartStates.from_clips(library)
    clips, steps = np.array([0, 3, 5]), np.array([0, 120, -1])
    start, ref = states.lookup(clips, steps), library.reference(clips, steps)
    assert not states.varied and set(start) == set(ARRAYS)
    np.testing.assert_array_equal(states.nearest_step(clips, steps), steps)
    for name in ("joint_pos", "joint_vel", "pen_pos_palm", "pen_quat_palm", "pen_ang_vel_palm"):
        np.testing.assert_array_equal(start[name].astype(np.float32), getattr(ref, name))
    np.testing.assert_array_equal(start["joint_target"], start["joint_pos"])
    assert not any(start[name].any() for name in ACTION_ARRAYS if name != "joint_target")
    assert start["joint_vel"][1].any() and not any(start[name][2].any() for name in VELOCITIES)

def test_a_recording_replaces_every_frame_but_the_first(library, tmp_path):
    clip, step, arrays = recording(library, [(0, 5), (0, 5), (0, 9), (2, 7)])
    path = tmp_path / "states.npz"
    StartStates.save(path, library, clip, step, arrays, teacher="somewhere")
    states, clips = StartStates.load(path, library), StartStates.from_clips(library)
    assert states.varied
    at = np.array([-1, 0, 3, 5, 8, 9, 400])
    np.testing.assert_array_equal(states.nearest_step(np.zeros(7, int), at), [-1, 0, 0, 5, 5, 9, 9])
    for choice, row in ((0.0, 0), (0.49, 0), (0.5, 1), (0.99, 1)):
        found = states.lookup(np.array([0]), np.array([5]), np.array([choice]))
        for name in ARRAYS:
            np.testing.assert_array_equal(found[name][0], arrays[name][row].astype(np.float64))
    for name, value in states.lookup(np.array([0, 1]), np.zeros(2, int)).items():
        np.testing.assert_array_equal(value, clips.lookup(np.array([0, 1]), np.zeros(2, int))[name])
def test_evaluation_starts_alternate_between_first_and_later_frames(library):
    n = library.num_clips
    clips, steps = evaluation_start(np.arange(20 * n), library.lengths)
    clips, steps = clips.reshape(20, n), steps.reshape(20, n)
    assert (clips == np.arange(n)).all() and not steps[::2].any()
    assert (steps[1::2] >= 1).all() and (steps[1::2] <= library.lengths - 2).all()
    fractions = np.sort(steps[1::2] / library.lengths, axis=0)
    assert np.diff(fractions, axis=0, prepend=0, append=1).max() < 0.2  # Spread over the whole clip.



def test_recording_rejects_wrong_motion_or_invalid_rows(library, tmp_path):
    path = tmp_path / "states.npz"
    clip, step, arrays = recording(library, [(0, 5)])
    StartStates.save(path, library, clip, step, arrays, clips={})
    with pytest.raises(ValueError, match="present motion"):
        StartStates.load(path, library)
    with pytest.raises(ValueError, match="after the first"):
        StartStates.save(path, library, clip, step * 0, arrays)
    arrays["action"][0, 0] = np.nan
    with pytest.raises(ValueError, match="action.*finite"):
        StartStates.save(path, library, clip, step, arrays)


@pytest.mark.parametrize("clips,file", [("multi_axis", "start_states.npz"), ("palm_synth", "start_states_palm_synth.npz")])
def test_shipped_starts_cover_every_interior_frame(clips, file):
    clip_dir = gym_env.MULTI_AXIS_OPTIONS["clip_dir"]
    library = load_library(clips, clip_dir=clip_dir)
    states = StartStates.load(clip_dir / file, library)
    assert states.varied and all(np.isfinite(array).all() for array in states.arrays.values())
    for start, end in zip(library.starts, library.ends, strict=True):
        assert (states.count[start + 1:end - 1] > 0).all()
    assert np.max(np.abs(states.arrays["joint_target"] - states.arrays["joint_pos"])) > 0.05


@pytest.fixture(scope="module", params=[MIMIC, BLIND])
def registered(request):
    gym_env.register("gymnasium")
    with closing(gym.make(request.param)) as env:
        yield env


@pytest.mark.sim
def test_registered_reset_and_step_are_seeded(registered):
    env = registered
    dims = (187, 340) if env.spec.id == MIMIC else (801, 294)
    assert env.action_space == gym.spaces.Box(-1, 1, (15,), np.float32)
    action = np.linspace(-0.2, 0.2, 15, dtype=np.float32)

    def sample(seed):
        obs, info = env.reset(seed=seed)
        assert env.observation_space.contains(obs) and isinstance(info, dict)
        assert (obs["actor"].shape, obs["critic"].shape) == tuple((n,) for n in dims)
        after, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(after)
        assert np.isfinite(reward) and isinstance(info, dict)
        assert not terminated and not truncated
        return obs["actor"], obs["critic"], after["actor"], after["critic"], reward

    first = sample(3)
    assert not np.array_equal(first[0], sample(7)[0])
    for expected, actual in zip(first, sample(3), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.sim
def test_divergent_solver_returns_finite_terminal_transition(registered, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    registered.reset(seed=8)
    env = registered.unwrapped
    env.data.joint("pen_freejoint").qvel[:] = np.nan
    obs, reward, terminated, truncated, info = registered.step(np.zeros(15, np.float32))
    assert terminated and not truncated and env.conditions["unstable"]
    assert np.isfinite(reward) and np.isfinite(list(info["log"].values())).all()
    assert all(np.isfinite(value).all() for value in obs.values())
    registered.reset(seed=8)
    assert np.isfinite(env.data.qpos).all()


@pytest.mark.sim
def test_failure_takes_precedence_over_the_horizon(registered):
    env = registered.unwrapped
    if registered.spec.id == MIMIC:
        options = {"clip": env.library.names[0], "frame": int(env.library.lengths[0]) - 2}
        horizon = "clip_completed"
    else:
        options = {}
        horizon = "time_out"
    for failed in (False, True):
        registered.reset(seed=3, options=options)
        if horizon == "time_out":
            env._episode.steps = env.task_spec.timing.max_episode_steps - 1
        if failed:
            env.data.joint("pen_freejoint").qpos[2] -= 0.3
        _, _, terminated, truncated, info = registered.step(np.zeros(15, np.float32))
        assert (terminated, truncated) == (failed, not failed)
        if not failed:
            assert info["log"][f"Episode_Termination/{horizon}"] == 1
        with pytest.raises(gym.error.ResetNeeded):
            env.step(np.zeros(15))
