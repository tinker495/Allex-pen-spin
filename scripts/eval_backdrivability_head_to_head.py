#!/usr/bin/env python3
"""CPU evaluation of hand backdrivability and grip force during bidirectional pen spinning.

    python scripts/eval_backdrivability_head_to_head.py --only-present --workers 4
    python scripts/eval_backdrivability_head_to_head.py --checkpoints \
        allex_low_grip=runs/blind_allex_low_grip geared_low_grip=runs/blind_geared_low_grip

Use the same seed range on every hardware preset. Transfer rows name the training
hardware, columns the test hardware. Video uses a separate scripted, noise-free trial.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

os.environ.update(
    CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", MUJOCO_GL="egl", LIBGL_ALWAYS_SOFTWARE="1",
    __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
    OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", LP_NUM_THREADS="1",
)
sys.path.insert(0, str(Path(__file__).resolve().parent))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

import eval_cradle_hub as hub
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core.dr_spec import DR_SPEC_PRESETS
from allex_pen_spin.paths import REPO_ROOT
from allex_pen_spin.viz.eval_policy import load_flashsac_policy, resolve_checkpoint_paths
from allex_pen_spin.viz.hud import _load_font


@dataclass(frozen=True)
class Arm:
    preset: str
    label: str
    short: str
    color: str
    checkpoint: str

    def hardware(self):
        spec = DR_SPEC_PRESETS[self.preset]
        return {"label": self.label, "preset": self.preset, "kp_scale": spec.kp_scale[0],
                "kv_scale": spec.kv_scale[0], "frictionloss_scale": spec.frictionloss_scale[0],
                "joint_damping": spec.joint_damping[0]}


ARMS = {
    "allex_low_grip": Arm("allex_low_grip", "ALLEX Low-Grip (Backdrivable)", "ALLEX Low-Grip",
                          "#00866a", "runs/blind_allex_low_grip"),
    "geared_low_grip": Arm("geared_low_grip", "Geared Hand Low-Grip", "Geared Low-Grip",
                           "#cf641f", "runs/blind_geared_low_grip"),
    "allex_nominal": Arm("nominal", "ALLEX Nominal PD", "ALLEX Nominal PD",
                         "#2867b1", "runs/blind_rlpd/best"),
    "geared_nominal": Arm("geared_nominal", "Geared Hand Stiff PD", "Geared Stiff PD",
                          "#934886", "runs/blind_geared_nominal"),
}
DT = hub.blind.DEFAULT_BLIND_TASK.timing.control_dt
TARGET = 2.5


def make_env(key, *, steps, play=False, **kwargs):
    return hub.make_env(hub.PLAY_ENV if play else hub.TRAIN_ENV, horizon=steps,
                        dr_spec=DR_SPEC_PRESETS[ARMS[key].preset], **kwargs)


def telemetry(state):
    """One control sample. Each link already stores a force magnitude in newtons."""
    links = state.hand_link_contact_force[0]
    tau, velocity = state.actuator_torque[0], state.joint_vel[0]
    return {
        "total_contact_force_n": float(links.sum()),
        "link_contact_force_n": float(links.max()),
        "fingertip_force_n": float(state.fingertip_contact_force[0].sum()),
        "torque_load_pct": float(np.mean(np.abs(tau) / hand.EFFORT_LIMIT) * 100),
        "mech_power_w": float(np.abs(tau * velocity).sum()),
        "joint_tracking_err_deg": float(np.rad2deg(np.abs(state.joint_target[0] - state.joint_pos[0]).mean())),
        "joint_vel_ratio": float(np.max(np.abs(velocity) / hand.VELOCITY_LIMIT)),
    }


def sample_metrics(samples):
    """Pool live samples, so neither short episodes nor per-episode P95s receive equal weight."""
    result = {}
    for name in samples[0]:
        values = np.array([s[name] for s in samples])
        if name in ("link_contact_force_n", "joint_vel_ratio"):
            result["max_" + name] = float(values.max())
        else:
            result["mean_" + name] = float(values.mean())
            if name in ("total_contact_force_n", "fingertip_force_n", "torque_load_pct"):
                result["p95_" + name] = float(np.percentile(values, 95))
    return result


def end_reason(env, terminated, truncated):
    if terminated:
        return next((k for k, v in env.conditions.items() if v and k != "time_out"), "terminated")
    return "time_out" if truncated else "horizon"


def rollout(policy, env, *, steps, seed, pool=None):
    obs, _ = env.reset(seed=seed)
    samples, rates = [], {"ccw": [], "cw": []}
    reward = 0.0
    for _ in range(steps):
        wx = float(env.omega_cmd_palm[0])
        obs, r, terminated, truncated, info = env.step(policy(obs))
        reward += float(r)
        samples.append(telemetry(env._episode.state))
        if abs(wx) > hub.SPINNING:
            rates["ccw" if wx > 0 else "cw"].append(float(info["spin_rate_along_cmd"]))
        if terminated or truncated:
            break
    if pool is not None:
        pool.extend(samples)
    spin = rates["ccw"] + rates["cw"]
    return {
        "seed": seed, "steps": len(samples), "horizon": steps,
        "survived": not terminated and len(samples) == steps,
        "end": end_reason(env, terminated, truncated),
        "spinning_steps": len(spin),
        "spin_rate_while_spinning": float(np.mean(spin)) if spin else None,
        **{d + "_steps": len(v) for d, v in rates.items()},
        **{d + "_spin_rate": float(np.mean(v)) if v else None for d, v in rates.items()},
        "net_rev": sum(spin) * env.task_spec.timing.control_dt / math.tau,
        "bridges_completed": int(env.commands.bridges_completed[0]),
        "reward_frac_of_max": reward / (steps * env.max_step_reward),
        **sample_metrics(samples),
    }


def summarize(rows, samples):
    def weighted(metric, weight):
        count = sum(r[weight] for r in rows)
        return sum(r[metric] * r[weight] for r in rows if r[weight]) / count if count else None

    return {
        "episodes": len(rows), "horizon": rows[0]["horizon"],
        "survival_rate": sum(r["survived"] for r in rows) / len(rows),
        **{"mean_" + k: float(np.mean([r[k] for r in rows]))
           for k in ("steps", "net_rev", "bridges_completed", "reward_frac_of_max")},
        "spin_rate_while_spinning": weighted("spin_rate_while_spinning", "spinning_steps"),
        "ccw_spin_rate": weighted("ccw_spin_rate", "ccw_steps"),
        "cw_spin_rate": weighted("cw_spin_rate", "cw_steps"),
        "drops": sum(r["end"] in hub.DROPS for r in rows),
        "ends": dict(Counter(r["end"] for r in rows)),
        **sample_metrics(samples), "rows": rows,
    }


def evaluate_episodes(policy, key, *, episodes=20, steps=400, seed=0):
    samples = []
    with closing(make_env(key, steps=steps)) as env:
        rows = [rollout(policy, env, steps=steps, seed=i, pool=samples) for i in range(seed, seed + episodes)]
    return summarize(rows, samples)


def hardware_bench(key):
    """Separate free index MCP step response from the loaded, paired pen perturbation."""
    with closing(make_env(key, steps=400, play=True)) as env:
        env.reset(seed=0)
        model, data = env.model, env.data
        dt = model.opt.timestep
        joints = [model.joint(n) for n in hand.ACTIVE_JOINT_NAMES]
        q = [j.qposadr[0] for j in joints]
        dof = [j.dofadr[0] for j in joints]
        kp = model.actuator_gainprm[env._actuators, 0]
        deadband = np.degrees(model.dof_frictionloss[dof] / kp)

        # Take the difference against the same evolving grasp to remove settling drift.
        mujoco.mj_step(model, data, round(0.10 / dt))
        reference = copy.copy(data)
        data.xfrc_applied[env._pen_body, 2] = -0.5
        for trial in (reference, data):
            mujoco.mj_step(model, trial, round(0.05 / dt))
        deflection = np.linalg.norm(data.qpos[q] - reference.qpos[q])

        env.reset(seed=0)
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        model.opt.gravity[:] = 0
        index = hand.ACTIVE_JOINT_NAMES.index("R_Index_MCP_Joint")
        start = data.qpos[q[index]]
        data.ctrl[env._actuators[index]] = start + 0.5
        response, velocity = [], []
        for _ in range(round(0.25 / dt)):
            mujoco.mj_step(model, data)
            response.append(data.qpos[q[index]] - start)
            velocity.append(abs(data.qvel[dof[index]]))
        reached = np.flatnonzero(np.array(response) >= 0.5 * (1 - math.exp(-1)))
        return {
            "mean_deadband_deg": float(deadband.mean()),
            "deadband_deg_by_joint": dict(zip(hand.ACTIVE_JOINT_NAMES, deadband.tolist(), strict=True)),
            "step_lag_ms": float((reached[0] + 1) * dt * 1000) if reached.size else None,
            "step_error_at_20ms_rad": float(0.5 - response[round(0.02 / dt) - 1]),
            "peak_velocity_rad_s": float(max(velocity)),
            "pen_deflection_mrad": float(deflection * 1000),
        }


# Load each checkpoint once in the parent. Spawned workers receive the same NumPy
# snapshots even when training replaces a checkpoint during the experiment.
def _init_workers(policies):
    global _policies
    _policies = policies


def _run_cell(train, test, count, steps, seed):
    return evaluate_episodes(_policies[train], test, episodes=count, steps=steps, seed=seed)


def evaluate(policies, args):
    result = {"matched": {}, "endurance": {}, "cross": {}}
    jobs = []
    for key in policies:
        jobs.append(("matched", key, key, args.episodes, args.steps, args.seed))
        if args.endurance_steps and args.endurance_seeds:
            jobs.append(("endurance", key, key, args.endurance_seeds, args.endurance_steps, args.seed))
        if args.cross_episodes:
            jobs.extend(("cross", key, test, args.cross_episodes, args.steps, args.seed) for test in ARMS)

    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)), mp_context=mp.get_context("spawn"),
                             initializer=_init_workers, initargs=(policies,)) as executor:
        futures = {executor.submit(_run_cell, *job[1:]): job[:3] for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            stage, train, test = futures[future]
            cell = future.result()
            if stage == "cross":
                result[stage].setdefault(train, {})[test] = cell
            else:
                result[stage][train] = cell
            elapsed = time.monotonic() - started
            print(f"[{i}/{len(jobs)}] {stage} {train} → {test}  {cell['survival_rate']:.0%} survival  "
                  f"{cell['mean_total_contact_force_n']:.2f} N  {elapsed:.0f}s elapsed  "
                  f"~{elapsed * (len(jobs) - i) / i:.0f}s left", flush=True)
    return result


# --- Figures -------------------------------------------------------------------------------------
INK, MUTED, GRID = "#182b40", "#53677c", "#dde5eb"


def figure(*, size, title, keys):
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    fig = Figure(figsize=size)
    fig.suptitle(title, x=0.055, y=0.974, ha="left", size=20, weight="bold", color=INK)
    fig.legend(handles=[Patch(color=ARMS[k].color, label=ARMS[k].label) for k in keys],
               loc="upper left", bbox_to_anchor=(0.05, 0.931), ncol=4, frameon=False,
               labelcolor=INK, fontsize=11, handlelength=1.1, columnspacing=2.4)
    return fig


def panel(ax, title):
    ax.set_title(title, loc="left", pad=23, fontsize=13, color=INK, weight="bold")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)


def save_png(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", dpi=300, facecolor="white")


def plot_summary(result, path):
    from matplotlib.ticker import MaxNLocator

    matched = result["matched"]
    keys = [k for k in ARMS if k in matched]
    fig = figure(size=(17, 10), title="Pen spinning   /   Backdrivability and grip force", keys=keys)
    axes = fig.subplots(2, 3).ravel()
    fig.subplots_adjust(left=0.055, right=0.974, bottom=0.11, top=0.818, wspace=0.34, hspace=0.58)
    colors = [ARMS[k].color for k in keys]
    x = np.arange(len(keys))
    labels = [ARMS[k].short.replace(" ", "\n", 1) for k in keys]

    def values(metric):
        return np.asarray([matched[k][metric] for k in keys], dtype=float)

    def categories(ax, title):
        panel(ax, title)
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.55, len(keys) - 0.45)
        ax.yaxis.set_major_locator(MaxNLocator(5))

    def dual(ax, title, left, right, a, b, percent=False):
        categories(ax, title)
        bars = ax.bar(x - 0.09, a, width=0.48, color=colors, alpha=0.88, label=left)
        ax.set_ylim(0, 115 if percent else max(0.01, max(a) * 1.22))
        ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=9, color=INK)
        other = ax.twinx()
        other.spines[:].set_visible(False)
        other.tick_params(length=0, colors=INK, labelsize=9)
        other.set_ylim(0, max(1, max(b) * 1.25))
        other.yaxis.set_major_locator(MaxNLocator(5))
        dots, = other.plot(x + 0.24, b, "D", color=INK, mec="white", ms=8, clip_on=False, label=right)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=MUTED, label=left), dots], frameon=False, loc="lower left",
                  bbox_to_anchor=(-0.04, 1), fontsize=8, ncol=2, handlelength=1, borderpad=0)

    dual(axes[0], "A    Survival and live reversals", "Survival (%) · left", "Reversals / episode · right",
         100 * values("survival_rate"), values("mean_bridges_completed"), percent=True)

    ax = axes[1]
    categories(ax, "B    Spin along command  (rad/s)")
    for offset, direction, hatch in [(-0.18, "ccw", None), (0.18, "cw", "///")]:
        rates = values(direction + "_spin_rate")
        ax.bar(x + offset, rates, 0.35, color=colors, hatch=hatch, edgecolor="white", label=direction.upper())
        for pos in x[np.isnan(rates)]:
            ax.text(pos + offset, 0, "–", ha="center", va="bottom", color=MUTED)
    ax.axhline(TARGET, color=INK, ls="--", lw=1.2, label="2.5 reference")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="lower left", bbox_to_anchor=(-0.04, 1), borderpad=0)

    ax = axes[2]
    categories(ax, "C    Contact force  (N)")
    for offset, metric, label, hatch in [(-0.18, "total_contact_force_n", "All links", None),
                                         (0.18, "fingertip_force_n", "Fingertips", "///")]:
        means = values("mean_" + metric)
        ax.bar(x + offset, means, 0.35, color=colors, edgecolor="white", hatch=hatch, label=label)
        p95 = values("p95_" + metric)
        ax.vlines(x + offset, means, p95, color=INK, lw=1.2)
        ax.plot(x + offset, p95, "_", ms=12, mew=2, color=INK, label="P95" if hatch else None)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="lower left", bbox_to_anchor=(-0.04, 1), borderpad=0)

    ax = axes[3]
    panel(ax, "D    Survival vs. grip force")
    force, survival = values("mean_total_contact_force_n"), 100 * values("survival_rate")
    # Only connect non-dominated observations, with lower force preferred at equal survival.
    order = np.lexsort((-survival, force))
    frontier = []
    for i in order:
        if not frontier or survival[i] > survival[frontier[-1]]:
            frontier.append(i)
    ax.plot(force[frontier], survival[frontier], ls="--", color=MUTED, lw=1.2)
    ax.scatter(force, survival, c=colors, s=95, edgecolors="white", zorder=3)
    xmax = max(0.01, max(force) * 1.65)
    ax.set(xlim=(-0.04 * xmax, xmax), ylim=(-5, 108), xlabel="Mean total force (N)", ylabel="Survival (%)")
    # Reserve a label column so ties at 100% and at 0% remain legible.
    for row, i in enumerate(np.argsort(survival)):
        y = 50 if len(keys) == 1 else 10 + 80 * row / (len(keys) - 1)
        ax.annotate(ARMS[keys[i]].short, (force[i], survival[i]), (xmax * 0.66, y),
                    arrowprops=dict(arrowstyle="-", color=colors[i], lw=0.9, shrinkB=6),
                    color=colors[i], fontsize=8, va="center", weight="bold")
    dual(axes[4], "E    Motor demand", "Torque load (%) · left", "Power (W) · right",
         values("mean_torque_load_pct"), values("mean_mech_power_w"))

    ax = axes[5]
    panel(ax, "F    Transfer survival  (%)")
    ax.grid(False)
    matrix = np.array([[result["cross"].get(k, {}).get(t, {}).get("survival_rate", np.nan)
                        for t in ARMS] for k in ARMS]) * 100
    ax.set_facecolor("#f0f2f4")
    ax.imshow(matrix, cmap="GnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(4), [arm.short.replace(" ", "\n", 1) for arm in ARMS.values()], fontsize=8)
    ax.set_yticks(range(4), [arm.short.replace(" ", "\n", 1) for arm in ARMS.values()], fontsize=8)
    ax.set_xlabel("Test hardware", color=MUTED)
    ax.set_ylabel("Training hardware", color=MUTED)
    for (row, col), v in np.ndenumerate(matrix):
        ax.text(col, row, "–" if np.isnan(v) else f"{v:.0f}", ha="center", va="center",
                weight="bold", color="white" if v >= 65 else INK)
    n = matched[keys[0]]["episodes"]
    fig.text(0.055, 0.025, f"Noisy switching   ·   {n} episode{'s' if n != 1 else ''} per matched pair"
             "   ·   Bars show means, caps show 95th percentiles in C   ·   Dashes indicate unavailable data",
             color=MUTED, fontsize=10)
    save_png(fig, path)


CURVES = {
    "Episode reward": ("episode_reward",),
    "Episode length  (steps)": ("episode_length", "Episode_Metrics/episode_steps"),
    "Live reversals per episode": ("Episode_Metrics/cradle_bridges_completed",
                                   "Episode_Metrics/bridges_completed", "bridges_completed"),
    "CCW spin  (rad/s)": ("Episode_Metrics/spin_rate_ccw",),
    "CW spin  (rad/s)": ("Episode_Metrics/spin_rate_cw",),
    "Survival  (%)": ("timeout_rate",),
}


def event_dir(path):
    if path.name == "params":
        path = path.parent
    for directory in (path, path.parent) if path.name == "best" else (path,):
        if any(directory.glob("events.out.tfevents.*")):
            return directory
    return None


def plot_learning_curves(paths, path):
    runs = {k: d for k, p in paths.items() if (d := event_dir(p))}
    if not runs:
        return False
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    logs = {k: EventAccumulator(str(d), size_guidance={"scalars": 0}).Reload() for k, d in runs.items()}
    fig = figure(size=(16, 9), title="Pen spinning   /   Training progress", keys=logs)
    axes = fig.subplots(2, 3).ravel()
    fig.subplots_adjust(top=0.80, bottom=0.10, left=0.065, right=0.97, hspace=0.58, wspace=0.29)
    for ax, (title, suffixes) in zip(axes, CURVES.items(), strict=True):
        # Use a common series type within a panel. Evaluation and training
        # returns have different sampling conditions and should not be mixed.
        prefix = "rollout/" if any("rollout/" + s in log.Tags()["scalars"]
                                   for s in suffixes for log in logs.values()) else "eval/"
        panel(ax, title + (" · evaluation" if prefix == "eval/" else ""))
        for key, log in logs.items():
            tags = log.Tags()["scalars"]
            tag = next((prefix + s for s in suffixes if prefix + s in tags), None)
            if not tag:
                continue
            data = log.Scalars(tag)
            scale = 100 if tag.endswith("timeout_rate") else 1
            ax.plot([s.step / 1e6 for s in data], [s.value * scale for s in data],
                    color=ARMS[key].color, lw=1.4, marker="." if len(data) < 30 else None)
        if not ax.lines:
            ax.text(0.5, 0.5, "Metric not logged", ha="center", transform=ax.transAxes, color=MUTED)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.set_xlabel("Environment steps (millions)", color=MUTED)
    save_png(fig, path)
    return True


# --- Synchronized video --------------------------------------------------------------------------
TILE_W, TILE_H = 800, 640
GREEN, AMBER, RED = (61, 213, 156), (255, 190, 75), (255, 106, 109)


VIDEO_BG, VIDEO_CARD, VIDEO_TRACK = "#0e1117", "#161b24", "#222935"
VIDEO_INK, VIDEO_SOFT = "#f0f3f8", "#b8c1cf"


def video_text(draw, xy, text, size, color=VIDEO_INK, weight="R", align="l"):
    font = _load_font(size, "bold" if weight in ("B", "M") else "regular")
    draw.text(xy, text, anchor=align + "m", fill=color, font=font)


def status_pill(draw, phase, color):
    right = TILE_W - 20
    left = right - _load_font(20, "bold").getlength(phase) - 32
    draw.rounded_rectangle((left, 11, right, 49), 19, fill=color)
    video_text(draw, ((left + right) / 2, 30), phase, 20, "white", "B", "m")


def force_color(force):
    return GREEN if force < 15 else AMBER if force <= 40 else RED


class VideoTrial:
    def __init__(self, key, policy, stack, steps):
        self.arm, self.policy = ARMS[key], policy
        self.env = stack.enter_context(closing(make_env(
            key, steps=steps, play=True, fixed_omega_cmd=hub.CCW, render_mode="rgb_array",
            camera_name="closeup", render_width=TILE_W, render_height=480,
        )))
        # Keep Mesa's buffers proportional to the tile instead of allocating a
        # full HD framebuffer and a 4096-square shadow map for every hand.
        vis = self.env.model.vis
        vis.global_.offwidth, vis.global_.offheight = TILE_W, 480
        vis.quality.shadowsize = 1024
        vis.quality.offsamples = 2
        self.obs, _ = self.env.reset(seed=0)
        self.net = 0.0
        self.end = None
        self.frozen = None
        self.requests = []

    def request(self, command, step):
        if self.end is None and not self.env.commands.bridging[0]:
            self.env.request_omega_cmd(command, via_cradle=True)
            self.obs = self.env._observe()
            self.requests.append({"step": step, "target_rad_s": command[0]})

    def advance(self):
        if self.end is not None:
            return
        wx = self.env.omega_cmd_palm[0]
        self.obs, _, terminated, truncated, info = self.env.step(self.policy(self.obs))
        if abs(wx) > hub.SPINNING:
            self.net += float(info["spin_rate_along_cmd"]) * DT / math.tau
        if terminated or truncated:
            self.end = end_reason(self.env, terminated, truncated)

    def tile(self):
        if self.frozen is not None:
            return self.frozen
        env = self.env
        phase = "HOLD" if env.commands.bridging[0] else hub.phase_of(env)
        color = {"SPIN CCW": "#3987e5", "SPIN CW": "#cf5121", "HOLD": "#69778d"}[phase]
        if self.end and self.end != "time_out":
            phase = "DROPPED" if self.end in hub.DROPS else "STALLED" if "stuck" in self.end else "STOPPED"
            color = "#c63f43"
        m = telemetry(env._episode.state)
        frame = Image.new("RGB", (TILE_W, TILE_H), VIDEO_CARD)
        frame.paste(Image.fromarray(env.render()), (0, 60))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 6, 59), fill=self.arm.color)
        video_text(draw, (24, 30), self.arm.short, 29, weight="B")
        status_pill(draw, phase, color)
        force = m["total_contact_force_n"]
        shade = force_color(force)
        fields = [
            (24, "GRIP FORCE", f"{force:.1f} N", shade),
            (236, "SPIN", f"{env._episode.omega_ema_palm[0]:+.2f} rad/s", VIDEO_INK),
            (468, "NET REV", f"{self.net:+.2f}", VIDEO_INK),
            (634, "TORQUE", f"{m['torque_load_pct']:.1f}%", VIDEO_INK),
        ]
        for x, label, value, ink in fields:
            video_text(draw, (x, 562), label, 16, VIDEO_SOFT, "M")
            video_text(draw, (x, 594), value, 26, ink, "B")
        draw.rounded_rectangle((24, 618, 204, 625), 3, fill=VIDEO_TRACK)
        if force > 0:
            draw.rounded_rectangle((24, 618, 24 + min(180, force * 3), 625), 3, fill=shade)
        if self.end:
            self.frozen = frame
        return frame


def record_video(policies, path, sheet_path, *, steps=600):
    """Seven synchronized snapshots including the endpoint, plus a force key in slot eight."""
    for out in (path, sheet_path):
        out.parent.mkdir(parents=True, exist_ok=True)
    cols, rows = min(len(policies), 2), math.ceil(len(policies) / 2)
    w, h = (TILE_W + 8) * cols - 8, (TILE_H + 8) * rows - 8 + 52
    sw, sh = w // cols, h // cols
    sheet = Image.new("RGB", (4 * sw, 2 * sh), VIDEO_BG)
    stamps = np.rint(np.linspace(0, steps, 7)).astype(int)
    schedule = {steps // 3: hub.CW, 2 * steps // 3: hub.CCW}
    with ExitStack() as stack:
        trials = {k: VideoTrial(k, policies[k], stack, steps) for k in ARMS if k in policies}
        writer = stack.enter_context(imageio.get_writer(
            str(path), fps=round(1 / (2 * DT)), codec="libx264", quality=8, pixelformat="yuv420p",
            macro_block_size=None, output_params=["-threads", "1"],
        ))
        started = time.monotonic()
        for step in range(steps + 1):
            if step in schedule:
                for trial in trials.values():
                    trial.request(schedule[step], step)
            encode = step < steps and step % 2 == 0
            if encode or step in stamps:
                frame = Image.new("RGB", (w, h), VIDEO_BG)
                draw = ImageDraw.Draw(frame)
                video_text(draw, (20, 26), "Bidirectional spin    /    2.5 rad/s", 22, VIDEO_SOFT, "M")
                video_text(draw, (w - 20, 26), f"{step * DT:05.2f} s", 23, VIDEO_INK, "B", "r")
                for i, trial in enumerate(trials.values()):
                    frame.paste(trial.tile(), ((i % cols) * (TILE_W + 8), 52 + (i // cols) * (TILE_H + 8)))
                if encode:
                    writer.append_data(np.asarray(frame))
                for i in np.flatnonzero(stamps == step):
                    thumb = frame.resize((sw, sh), Image.Resampling.LANCZOS)
                    sheet.paste(thumb, (int(i % 4) * sw, int(i // 4) * sh))
            if step < steps:
                for trial in trials.values():
                    trial.advance()
            if step and (step % 50 == 0 or step == steps):
                elapsed = time.monotonic() - started
                print(f"Video {step}/{steps} steps  {elapsed:.0f}s elapsed  "
                      f"~{elapsed * (steps - step) / step:.0f}s left", flush=True)
        summary = {k: {"end": t.end or "horizon", "requests": t.requests,
                       "bridges_completed": int(t.env.commands.bridges_completed[0])} for k, t in trials.items()}
    draw = ImageDraw.Draw(sheet)
    x, y = 3 * sw + 36, sh + sh // 2
    video_text(draw, (x, y - 116), "Total contact force", 31, weight="B")
    for i, (shade, text) in enumerate([(GREEN, "Below 15 N"), (AMBER, "15–40 N"), (RED, "Above 40 N")]):
        cy = y - 53 + 42 * i
        draw.rounded_rectangle((x, cy - 5, x + 64, cy + 5), 4, fill=shade)
        video_text(draw, (x + 86, cy), text, 23)
    video_text(draw, (x, y + 95), "Net revolutions follow the commanded direction.", 20, VIDEO_SOFT)
    video_text(draw, (x, y + 127), "Torque is the mean share of motor limits.", 20, VIDEO_SOFT)
    sheet.save(sheet_path)
    return summary


# --- Report and command line ---------------------------------------------------------------------
METHODS = {
    "task": "Noisy switching with a sampled grasp. Survival requires reaching the horizon without failure.",
    "spin": "Spin is signed along the active command. Net revolutions integrate that rate outside Hold. "
            "Noisy commands vary from 0.5 to 4.5 rad/s. The scripted video requests 2.5 rad/s.",
    "force": "Force is the sum of pen contact magnitudes over hand links or over the five distal links. "
             "Fingertips are a subset of the total. Means and percentiles pool live control steps.",
    "motor": "Torque load averages the absolute fraction of each motor limit. Power sums absolute joint powers.",
    "bench": "Deadband is friction loss divided by proportional gain. Lag measures time to 63.2% of a "
             "0.5 rad index MCP step without gravity or contact over 250 ms. Deflection is the norm of "
             "active joint displacement relative to an unforced copy after a 0.5 N downward pen load for "
             "50 ms following 100 ms of settling in the ready grasp.",
}


def report_path(path):
    """Path text for reports: relative inside the repository, with the caller's symlinks kept."""
    path = Path(os.path.abspath(path))
    root = REPO_ROOT.resolve()
    for parent in path.parents:
        if parent.resolve() == root:
            return path.relative_to(parent).as_posix()
    return str(path)


def checkpoint_metadata(metadata, checkpoint, params_dir, run_json):
    """Name the loaded files by the requested checkpoint path instead of its resolved target."""
    root = checkpoint.resolve()
    return metadata | {
        name: None if file is None else report_path(checkpoint / os.path.relpath(file, root))
        for name, file in (("params_dir", params_dir), ("run_json", run_json))
    }


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def markdown(result):
    lines = ["# Backdrivability and grip force", ""]
    for key, meta in result["checkpoints"].items():
        if meta["train_steps_count"] == 0:
            lines.extend([f"**Interim result** — {ARMS[key].label} reports zero training steps. "
                          "This checkpoint may still contain its initialization.", ""])
    lines.extend([*METHODS.values(), ""])
    for group, label in [("matched", "Matched hardware"), ("endurance", "Endurance")]:
        if not result[group]:
            continue
        sample = next(iter(result[group].values()))
        lines.extend([f"## {label}", "", f"{sample['episodes']} episodes × {sample['horizon']} steps per hand", "",
                      "| Hand | Survival | Steps | CCW / CW (rad/s) | Rev | Reversals | Reward / max | Drops |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key, arm in ARMS.items():
            if r := result[group].get(key):
                lines.append(f"| {arm.label} | {r['survival_rate']:.1%} | {r['mean_steps']:.1f} | "
                             f"{fmt(r['ccw_spin_rate'])} / {fmt(r['cw_spin_rate'])} | {r['mean_net_rev']:.2f} | "
                             f"{r['mean_bridges_completed']:.2f} | {r['mean_reward_frac_of_max']:.1%} | {r['drops']} |")
        lines.extend(["", "| Hand | Total mean / P95 (N) | Tips mean / P95 (N) | Torque mean / P95 | Power (W) |",
                      "|---|---:|---:|---:|---:|"])
        for key, arm in ARMS.items():
            if r := result[group].get(key):
                lines.append(f"| {arm.label} | {r['mean_total_contact_force_n']:.2f} / {r['p95_total_contact_force_n']:.2f} "
                             f"| {r['mean_fingertip_force_n']:.2f} / {r['p95_fingertip_force_n']:.2f} "
                             f"| {r['mean_torque_load_pct']:.1f}% / {r['p95_torque_load_pct']:.1f}% "
                             f"| {r['mean_mech_power_w']:.2f} |")
        lines.append("")
    if result["cross"]:
        lines.extend(["## Transfer", "", "Cells show survival / spin (rad/s) / mean total force (N).", "",
                      "| Trained on ↓  Tested on → | " + " | ".join(a.short for a in ARMS.values()) + " |",
                      "|---|---:|---:|---:|---:|"])
        for key, arm in ARMS.items():
            if key in result["cross"]:
                cells = []
                for test in ARMS:
                    r = result["cross"][key][test]
                    cells.append(f"{r['survival_rate']:.1%} / {fmt(r['spin_rate_while_spinning'])} / "
                                 f"{r['mean_total_contact_force_n']:.2f}")
                lines.append(f"| {arm.short} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Hardware bench", "",
                  "| Hand | Mean deadband (°) | Lag (ms) | Peak speed (rad/s) | Deflection (mrad) |",
                  "|---|---:|---:|---:|---:|"])
    for key, r in result["bench"].items():
        lines.append(f"| {ARMS[key].label} | {r['mean_deadband_deg']:.3f} | {fmt(r['step_lag_ms'])} "
                     f"| {r['peak_velocity_rad_s']:.2f} | {r['pen_deflection_mrad']:.3f} |")
    return "\n".join(lines) + "\n"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("checkpoints", "tb-runs"):
        parser.add_argument("--" + option, nargs="+", action="extend", metavar="ARM=DIR",
                            help="One or more mappings for " + ", ".join(ARMS))
    for name, default in [("episodes", 20), ("steps", 400), ("cross-episodes", 10), ("endurance-steps", 1000),
                          ("endurance-seeds", 5), ("seed", 0), ("workers", 4), ("video-steps", 600)]:
        parser.add_argument("--" + name, type=int, default=default, help=f"Default {default}")
    base = Path("runs/backdrivability_head_to_head")
    for name, filename in [("json", "results.json"), ("md", "report.md"), ("plot", "summary.png"),
                           ("video", "comparison.mp4"), ("contact-sheet", "contact_sheet.png"),
                           ("learning-curves", "learning_curves.png")]:
        parser.add_argument("--out-" + name, type=Path, default=base / filename)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--only-present", action="store_true", help="Skip absent or incomplete checkpoints")
    args = parser.parse_args(argv)
    if min(args.episodes, args.steps, args.workers) < 1 or args.video_steps < 3:
        parser.error("episodes, steps and workers must be positive, video-steps must be at least 3")
    if min(args.seed, args.cross_episodes, args.endurance_steps, args.endurance_seeds) < 0:
        parser.error("seed, cross-episodes, endurance-steps and endurance-seeds must be nonnegative")

    def mapping(items):
        paths = {}
        for item in items or []:
            key, _, path = item.partition("=")
            if key not in ARMS or not path or key in paths:
                parser.error(f"Invalid or duplicate ARM=DIR mapping {item!r}")
            paths[key] = Path(path).expanduser()
        return {k: paths[k] for k in ARMS if k in paths}

    args.checkpoints = mapping(args.checkpoints)
    if not args.checkpoints:
        args.checkpoints = {k: Path(a.checkpoint) for k, a in ARMS.items()}
    args.tb_runs = mapping(args.tb_runs)
    return args


def main(argv=None):
    args = parse_args(argv)
    policies, checkpoints = {}, {}
    for key, path in args.checkpoints.items():
        try:
            params, run_json = resolve_checkpoint_paths(path)
        except FileNotFoundError:
            if not args.only_present:
                raise
            print(f"Skipping {key} (no complete checkpoint at {path})", flush=True)
            continue
        policies[key] = load_flashsac_policy(params)
        checkpoints[key] = checkpoint_metadata(policies[key].metadata, path, params, run_json)
        if checkpoints[key]["train_steps_count"] == 0:
            print(f"Interim checkpoint for {key} reports zero training steps.", flush=True)
    if not policies:
        print("No complete checkpoints available.")
        return
    result = {
        "methods": METHODS, "seed": args.seed, "control_dt_s": DT,
        "hardware": {k: arm.hardware() for k, arm in ARMS.items()},
        "checkpoints": checkpoints,
        "bench": {k: hardware_bench(k) for k in ARMS},
        **evaluate(policies, args),
    }
    for path in (args.out_json, args.out_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(markdown(result), encoding="utf-8")
    args.out_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    plot_summary(result, args.out_plot)
    paths = {k: args.checkpoints[k] for k in policies} | args.tb_runs
    if plot_learning_curves(paths, args.out_learning_curves):
        print(f"Training curves saved to {args.out_learning_curves}", flush=True)
    if not args.skip_video:
        result["video"] = record_video(policies, args.out_video, args.out_contact_sheet, steps=args.video_steps)
        args.out_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Report saved to {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
