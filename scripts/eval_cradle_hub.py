#!/usr/bin/env python3
"""Check a Blind student on the Cradle-Hub task in CPU MuJoCo: a showcase video and noisy episodes.

The video scripts CCW -> Cradle Hold -> CW -> Cradle Hold -> CCW on ``BlindCradleHub-Gym-Play-v0``. Every reversal
goes through the live cradle gate, so a reversal that the student cannot verify never starts. The standalone check
spins CCW and CW from the ready grasp on the Play task without noise. ``--sweep-speeds`` repeats that check at other
speeds and adds a Hold. ``--endurance-steps`` runs long rollouts, without noise, with noise, and on the task's own
switching schedule. The episodes run ``BlindCradleHub-Gym-v0`` with sensor noise and its own command schedule.
Nothing here uses the GPU.

    python scripts/eval_cradle_hub.py --checkpoint runs/blind_dagger \
        --video docs/videos/blind_dagger_cradle_hub.mp4 --json runs/blind_dagger/cradle_hub_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["JAX_PLATFORMS"] = "cpu"
# One math thread: the policy is small, and parallel evaluations with default thread pools oversubscribe the CPU.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import blind_spec as blind
from allex_pen_spin.registration import register_all
from allex_pen_spin.viz.eval_policy import load_flashsac_policy
from allex_pen_spin.viz.hud import draw_rollout_hud
from allex_pen_spin.viz.video import hstack_frames

CCW, CW = (2.5, 0.0, 0.0), (-2.5, 0.0, 0.0)
SPINNING = 0.1  # rad/s, the threshold of the cradle bridge.
DROPS = ("dropped", "far_from_palm")


PLAY_ENV, TRAIN_ENV = "AllexPenSpin-BlindCradleHub-Gym-Play-v0", "AllexPenSpin-BlindCradleHub-Gym-v0"


def make_env(env_id: str, *, horizon: int = 0, **kwargs):
    """``horizon`` lengthens the episode when it is above the task's time limit, so a long rollout is not truncated."""
    register_all("gymnasium")
    timing = blind.DEFAULT_BLIND_TASK.timing
    if horizon > timing.max_episode_steps:
        timing = replace(timing, episode_length_s=horizon * timing.control_dt)
        kwargs["task_spec"] = replace(blind.DEFAULT_BLIND_TASK, timing=timing)
    return gym.make(env_id, disable_env_checker=True, **kwargs).unwrapped


def phase_of(env) -> str:
    if env.commands.bridging[0]:
        return "BRIDGING (CRADLE HOLD)"
    wx = float(env.omega_cmd_palm[0])
    if abs(wx) <= SPINNING:
        return "HOLD"
    return "SPIN CCW" if wx > 0 else "SPIN CW"


def record_video(
    policy, path: Path | None, *, steps: int = 750, first_switch: int = 200, dwell: int = 200, speed: float = 2.5,
    first_dir: float = 1.0,
) -> dict:
    """The scripted reversal showcase. ``path=None`` runs the same script without rendering, to search settings."""
    env = make_env(
        "AllexPenSpin-BlindCradleHub-Gym-Play-v0",
        # A fixed command keeps the sampled schedule off. Requests still go through the cradle gate.
        fixed_omega_cmd=(first_dir * speed, 0.0, 0.0),
        horizon=steps,
        render_mode="rgb_array" if path is not None else None,
        render_width=640,
        render_height=640,
    )
    assert env.options.actor_obs_dim == blind.BLIND_ACTOR_DEFAULT_OBS_DIM and not env.obs_noise
    dt = env.task_spec.timing.control_dt
    gate = env.commands.spec.cradle_bridge
    obs, _ = env.reset(seed=0)
    axis = env._episode.state.pen_axis_palm[0].copy()
    net = 0.0
    requests: list[dict] = []
    segments: list[dict] = []
    end = "horizon"
    writer_context = nullcontext()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        writer_context = imageio.get_writer(
            str(path), fps=50, codec="libx264", pixelformat="yuv420p", quality=8, macro_block_size=None
        )

    def frame(step: int, omega_x: float) -> np.ndarray:
        views = []
        for camera in ("closeup", "top"):
            env.camera_name = camera
            views.append(env.render())
        phase = phase_of(env) if end == "horizon" else f"FAIL: {end}"
        return draw_rollout_hud(
            hstack_frames(views),
            title="BLIND 100% (801D proprio, no vision/teacher/clip)",
            step=step,
            sim_time_s=step * dt,
            status=phase,
            omega_cmd=env.omega_cmd_palm,
            signed_spin_rev=net,
            extra_tags={
                "wx_meas": f"{omega_x:+5.2f} rad/s",
                "cradle_streak": f"{int(env.commands.cradle_streak[0])}/{gate.min_hold_steps}",
                "bridges": f"{int(env.commands.bridges_completed[0])}",
            },
        )

    with writer_context as writer:
        for step in range(steps):
            released = int(env.commands.bridges_completed[0])
            # A reversal waits until the last one was released, or it would replace the pending command.
            due = None
            if not requests:
                due = (-first_dir * speed, 0.0, 0.0) if step >= first_switch else None
            elif requests[-1]["released_step"] is not None and step >= requests[-1]["released_step"] + dwell:
                due = (-requests[-1]["target_wx"], 0.0, 0.0)
            if due is not None:
                env.request_omega_cmd(due, via_cradle=True)
                obs = env._observe()
                requests.append({"step": step, "target_wx": due[0], "released_step": None, "max_streak": 0})

            command = env.omega_cmd_palm
            phase = phase_of(env)
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            now = env._episode.state.pen_axis_palm[0]
            omega = blind.compute_axis_rotation_vector(axis, now, dt)
            axis = now.copy()
            commanded = float(np.linalg.norm(command))
            if commanded > SPINNING:
                net += float(omega @ command) / commanded * dt / math.tau
            if not segments or segments[-1]["phase"] != phase:
                segments.append({"phase": phase, "start": step, "steps": 0, "wx_sum": 0.0})
            segments[-1]["steps"] += 1
            segments[-1]["wx_sum"] += float(omega[0])
            if requests and requests[-1]["released_step"] is None:
                requests[-1]["max_streak"] = max(requests[-1]["max_streak"], int(env.commands.cradle_streak[0]))
                if int(env.commands.bridges_completed[0]) > released:
                    requests[-1]["released_step"] = step + 1
                    requests[-1]["max_streak"] = gate.min_hold_steps
            if terminated or truncated:
                end = next((name for name, flag in env.conditions.items() if flag), "terminated")
            if writer is not None:
                image = frame(step + 1, float(env._episode.omega_ema_palm[0]))
                writer.append_data(image)
                if terminated or truncated:
                    for _ in range(50):
                        writer.append_data(image)
            if terminated or truncated:
                break
    result = {
        "path": None if path is None else str(path),
        "speed_rad_s": speed,
        "first_direction": "ccw" if first_dir > 0 else "cw",
        "dwell_steps": dwell,
        "steps": step + 1,
        "horizon": steps,
        "end": end,
        "net_rev_along_cmd": net,
        "bridges_completed": int(env.commands.bridges_completed[0]),
        "requests": requests,
        "segments": [
            {"phase": s["phase"], "start": s["start"], "steps": s["steps"], "mean_wx_rad_s": s["wx_sum"] / s["steps"]}
            for s in segments
        ],
    }
    env.close()
    return result


def rollout(policy, env, *, steps: int, seed: int) -> dict:
    """One rollout under whatever command ``env`` gives, fixed or scheduled."""
    dt = env.task_spec.timing.control_dt
    obs, _ = env.reset(seed=seed)
    axis = env._episode.state.pen_axis_palm[0].copy()
    start_axis, start_pos = axis.copy(), env._episode.state.pen_pos_palm[0].copy()
    rates: list[float] = []
    spinning_rates: list[float] = []
    net = path = reward = max_offset = max_tilt = 0.0
    bridge_requests = 0
    end = "horizon"
    failed = False
    for count in range(1, steps + 1):
        command = env.omega_cmd_palm
        speed = float(np.linalg.norm(command))
        waiting = bool(env.commands.bridging[0])
        obs, step_reward, terminated, truncated, info = env.step(policy(obs))
        reward += float(step_reward)
        bridge_requests += int(env.commands.bridging[0] and not waiting)
        state = env._episode.state
        now = state.pen_axis_palm[0]
        omega = blind.compute_axis_rotation_vector(axis, now, dt)
        axis = now.copy()
        path += float(np.linalg.norm(omega)) * dt / math.tau
        max_offset = max(max_offset, float(np.linalg.norm(state.pen_pos_palm[0] - start_pos)))
        max_tilt = max(max_tilt, math.degrees(math.acos(float(np.clip(now @ start_axis, -1.0, 1.0)))))
        rates.append(float(info["spin_rate_along_cmd"]))
        if speed > SPINNING:
            spinning_rates.append(rates[-1])
            net += float(omega @ command) / speed * dt / math.tau
        if terminated or truncated:
            end = next((name for name, flag in env.conditions.items() if flag), "terminated")
            failed = terminated
            break
    return {
        "seed": seed,
        "steps": count,
        "horizon": steps,
        "end": end,
        "survived": not failed and count == steps,
        "bridge_requests": bridge_requests,
        "bridges_completed": int(env.commands.bridges_completed[0]),
        "spin_rate_along_cmd": float(np.mean(rates)),
        "spin_rate_while_spinning": float(np.mean(spinning_rates)) if spinning_rates else None,
        "spinning_steps": len(spinning_rates),
        "net_rev": float(sum(spinning_rates) * dt / math.tau),
        "net_rev_along_cmd": net,
        "path_rev": path,
        "max_pos_offset_mm": max_offset * 1000.0,
        "max_axis_tilt_deg": max_tilt,
        "reward": reward,
        "reward_frac_while_alive": reward / (count * env.max_step_reward),
        "reward_frac_of_max": reward / (steps * env.max_step_reward),
    }


def summarize(rows: list[dict]) -> dict:
    mean = lambda name: float(np.mean([row[name] for row in rows if row[name] is not None]))
    spinning_total = sum(row["spinning_steps"] for row in rows)
    return {
        "episodes": len(rows),
        "horizon": rows[0]["horizon"],
        "survival_rate": mean("survived"),
        "mean_steps": mean("steps"),
        "mean_bridge_requests": mean("bridge_requests"),
        "mean_bridges_completed": mean("bridges_completed"),
        "mean_spin_rate_along_cmd": mean("spin_rate_along_cmd"),
        "spin_rate_while_spinning": sum(
            row["spin_rate_while_spinning"] * row["spinning_steps"] for row in rows if row["spinning_steps"]
        ) / max(spinning_total, 1),
        "mean_net_rev": mean("net_rev"),
        "mean_net_rev_along_cmd": mean("net_rev_along_cmd"),
        "mean_reward": mean("reward"),
        "mean_reward_frac_of_max": mean("reward_frac_of_max"),
        "mean_reward_frac_while_alive": mean("reward_frac_while_alive"),
        "drops": sum(row["end"] in DROPS for row in rows),
        "ends": {name: sum(row["end"] == name for row in rows) for name in sorted({row["end"] for row in rows})},
        "rows": rows,
    }


def evaluate_episodes(policy, *, episodes: int = 10, steps: int = 400, seed: int = 0, **env_kwargs) -> dict:
    env = make_env(TRAIN_ENV, horizon=steps, **env_kwargs)
    assert env.obs_noise
    rows = [rollout(policy, env, steps=steps, seed=seed + index) for index in range(episodes)]
    env.close()
    return summarize(rows)


def evaluate_command(policy, command, *, steps: int = 500, noise: bool = False, seeds: int = 1) -> dict:
    """Rollouts from the ready grasp with one command. No bridge is requested. ``noise`` adds sensor noise and jitter."""
    kwargs = {"obs_noise": True, "pos_jitter_m": 0.001, "yaw_jitter_rad": 0.02} if noise else {}
    env = make_env(PLAY_ENV, horizon=steps, fixed_omega_cmd=tuple(command), **kwargs)
    assert env.obs_noise == noise
    rows = [rollout(policy, env, steps=steps, seed=seed) for seed in range(seeds)]
    for row in rows:
        row["mean_spin_rate_along_cmd"] = row["net_rev_along_cmd"] * math.tau / (row["steps"] * env.task_spec.timing.control_dt)
    env.close()
    return summarize(rows) if noise else rows[0]


def evaluate_standalone(policy, *, steps: int = 500) -> dict:
    """Noise-free rollouts from the ready grasp with one command each, CCW and CW. No bridge is requested."""
    return {name: evaluate_command(policy, command, steps=steps) for name, command in (("ccw", CCW), ("cw", CW))}


def speed_sweep(policy, speeds, *, steps: int = 500) -> list[dict]:
    """``evaluate_command`` for CCW and CW at every speed, and for Hold."""
    cases = [(name, speed, (sign * speed, 0.0, 0.0)) for speed in speeds for name, sign in (("ccw", 1.0), ("cw", -1.0))]
    cases.append(("hold", 0.0, (0.0, 0.0, 0.0)))
    return [
        {"dir": name, "speed": speed, **evaluate_command(policy, command, steps=steps)}
        for name, speed, command in cases
    ]


def evaluate_endurance(policy, *, steps: int = 1500, seeds: int = 5) -> dict:
    """Long rollouts: CCW and CW without and with noise, and the task's switching schedule with noise."""
    results = {}
    for name, command in (("ccw", CCW), ("cw", CW)):
        results[f"{name}_clean"] = evaluate_command(policy, command, steps=steps)
        results[f"{name}_noisy"] = evaluate_command(policy, command, steps=steps, noise=True, seeds=seeds)
    results["switching_noisy_ready_grasp"] = evaluate_episodes(
        policy, episodes=seeds, steps=steps, init_grasp_pool=False
    )
    results["switching_noisy_grasp_pool"] = evaluate_episodes(policy, episodes=seeds, steps=steps)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Run directory of a Blind (801D) student")
    parser.add_argument("--video", type=Path, default=None, help="Write the showcase MP4 here")
    parser.add_argument("--episodes", type=int, default=10, help="Noisy evaluation episodes. 0 skips them")
    parser.add_argument("--steps", type=int, default=400, help="Steps per evaluation episode")
    parser.add_argument("--standalone-steps", type=int, default=500, help="Noise-free CCW and CW steps. 0 skips them")
    parser.add_argument("--video-steps", type=int, default=750, help="Length of the showcase video")
    parser.add_argument("--video-dwell", type=int, default=200, help="Steps between a release and the next reversal")
    parser.add_argument("--video-speed", type=float, default=2.5, help="Spin speed of the showcase (rad/s)")
    parser.add_argument("--video-first", choices=("ccw", "cw"), default="ccw", help="Direction the showcase starts in")
    parser.add_argument("--sweep-speeds", type=float, nargs="*", default=(), help="CCW, CW (rad/s) and Hold sweep")
    parser.add_argument("--endurance-steps", type=int, default=0, help="Steps per endurance rollout. 0 skips them")
    parser.add_argument("--endurance-seeds", type=int, default=5, help="Rollouts per noisy endurance case")
    parser.add_argument("--json", type=Path, default=None, help="Write all results here")
    args = parser.parse_args()
    policy = load_flashsac_policy(args.checkpoint)
    results: dict = {"checkpoint": str(args.checkpoint), "joints": hand.NUM_ACTIVE}
    if args.video is not None:
        results["video"] = record_video(
            policy, args.video, steps=args.video_steps, dwell=args.video_dwell, speed=args.video_speed,
            first_dir=1.0 if args.video_first == "ccw" else -1.0,
        )
        print(json.dumps(results["video"], indent=2), flush=True)
    if args.standalone_steps > 0:
        results["standalone"] = evaluate_standalone(policy, steps=args.standalone_steps)
        print(json.dumps(results["standalone"], indent=2), flush=True)
    if args.sweep_speeds:
        results["speed_sweep"] = speed_sweep(policy, args.sweep_speeds)
        print(json.dumps(results["speed_sweep"], indent=2), flush=True)
    if args.endurance_steps > 0:
        results["endurance"] = evaluate_endurance(policy, steps=args.endurance_steps, seeds=args.endurance_seeds)
        print(json.dumps(results["endurance"], indent=2), flush=True)
    if args.episodes > 0:
        results["episodes"] = evaluate_episodes(policy, episodes=args.episodes, steps=args.steps)
        print(json.dumps(results["episodes"], indent=2), flush=True)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
