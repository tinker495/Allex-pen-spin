#!/usr/bin/env python3
"""Mimic, Blind DAgger and Blind RLPD side by side on one 30 s sweep of the palm-normal motions through the hold.

    MUJOCO_GL=egl python scripts/render_3way_comparison.py --search-only   # score every checkpoint, no video
    MUJOCO_GL=egl python scripts/render_3way_comparison.py                 # score, choose, render

``compose_hub_chain`` stitches the reference for the Mimic teacher. Its segments give the timeline of spin commands
``(wx, 0, 0)`` for the Blind students, which see neither the clip nor the pen. ``--clamp``
limits their speed, and by default they get the exact mean spin of each clip. The rollouts in the video run once in CPU
MuJoCo without noise, and a policy that loses the pen stays frozen on that frame. The same sweep is repeated with sensor
noise, because one clean run can be lucky.

There are two ways to give the students their commands:

``timed``  The command changes exactly on the timeline, so all panels are always in the same stage. The live hold gate
           of the task is bypassed: a spin starts even if the pen is not verified to rest in the hand.
``gated``  ``set_omega_cmd`` of the task. A new spin waits until the gate has verified the hold, so it can start late.

Every checkpoint is scored with every clamp and mode on the same sweep, and the metrics file lists all of them. The video
shows, for each student, the checkpoint that keeps the pen longest under the commands of the video.
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["JAX_PLATFORMS"] = "cpu"

import argparse
import json
import math
import multiprocessing as mp
import shutil
import sys
import tempfile
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import partial
from itertools import pairwise
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import build_cradle_hub as hub
import eval_cradle_hub as blind_eval

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import blind_spec as blind
from allex_pen_spin.core import cradle_hub as ch
from allex_pen_spin.viz.eval_policy import load_flashsac_policy
from allex_pen_spin.viz.hud import _load_font

# This order fits all five motions into 30 s. Bridges join a spoke at fixed frames, so only the last spoke can be cut,
# and that has to be the long clip_001.
SPOKES = ("synth_palm_spin_cw", "synth_palm_spin_ccw", "synth_palm_spin_cw_med", "synth_palm_spin_ccw_med", "clip_001")
MOTIONS = {
    "synth_palm_spin_cw": "CW fast", "synth_palm_spin_ccw": "CCW fast", "synth_palm_spin_cw_med": "CW medium",
    "synth_palm_spin_ccw_med": "CCW medium", "clip_001": "Human CCW (clip_001)",
}  # fmt: skip
STEPS, DT, STRIDE = 1500, 0.02, 2
MIMIC = "runs/mimic"
DAGGER = ("runs/blind_dagger", "runs/blind_dagger/last")
RLPD = ("runs/blind_rlpd",)
PLAYED = (MIMIC, *DAGGER, *RLPD)
CLAMPS = (None, 2.5, 2.0, 1.6)
MODES = ("timed", "gated")
VIDEOS = ROOT / "docs/videos"
NAME = "allex_mimic_vs_dagger_vs_rlpd_30s"


@dataclass(frozen=True)
class Stage:
    start: int  # first control step
    end: int  # one past the last
    label: str
    motion: str  # clip name, or the hub
    clip_omega_palm: tuple[float, float, float]  # mean spin of the clip, 0 in the cradle

    def command(self, clamp: float | None) -> float:
        wx = self.clip_omega_palm[0]
        return wx if clamp is None else float(np.clip(wx, -clamp, clamp))


@dataclass
class Run:
    """``wx[k]`` and the others belong to the control step ``k``."""

    checkpoint: str
    clamp: float | None = None
    mode: str = "reference"
    wx: list[float] = field(default_factory=list)  # Spin about the palm normal, from the pen axis of two steps.
    command: list[float] = field(default_factory=list)  # What the policy was told.
    waiting: list[bool] = field(default_factory=list)  # A spin is pending at the cradle gate.
    offset_mm: list[float] = field(default_factory=list)  # Distance of the pen from the ready grasp.
    end: str = "completed"
    frames: list[np.ndarray] = field(default_factory=list)  # (view, H, W, 3), every STRIDE steps

    @property
    def steps(self) -> int:
        return len(self.wx)

    @property
    def dropped(self) -> bool:
        return self.end != "completed"


def build_timeline() -> tuple[ch.HubChain, list[Stage]]:
    """The reference clip of ``STEPS`` steps, and its stages. A bridge out of the cradle already counts as the spin."""
    manifest = ch.CradleHubManifest.load(hub.OUTPUT)
    chain = ch.compose_hub_chain(SPOKES, manifest, hub.DWELL_FRAMES, hub.kinematic_model(), STEPS + 1)
    stages: list[Stage] = []
    for index, name in enumerate(chain.phase_names):
        part = chain.segment_slices[index]
        omega = tuple(float(v) for v in chain.omega_cmd_palm[part.start])
        motion = name.removeprefix("bridge_out_") if any(omega) else ch.PALM_CRADLE_HUB_CLIP
        end = min(part.stop, STEPS)
        if stages and stages[-1].motion == motion:
            stages[-1] = Stage(stages[-1].start, end, stages[-1].label, motion, omega)
        else:
            stages.append(Stage(part.start, end, MOTIONS.get(motion, "Hold"), motion, omega))
    if stages[0].start != 0 or stages[-1].end != STEPS or any(a.end != b.start for a, b in pairwise(stages)):
        raise ValueError("The stages do not cover the sweep")
    return chain, stages


def stage_at(stages: list[Stage], step: int) -> int:
    return next((i for i, stage in enumerate(stages) if step < stage.end), len(stages) - 1)


# --- Rollouts -------------------------------------------------------------------------------------------
def capture(env, run: Run) -> None:
    views = []
    for camera in ("closeup", "top"):
        env.camera_name = camera
        views.append(env.render())
    run.frames.append(np.stack(views))


def finish_step(env, run: Run, before: np.ndarray, command: float, waiting: bool, terminated: bool, render: bool) -> np.ndarray:
    state = env.get_state()
    now = state.pen_axis_palm[0].copy()
    run.offset_mm.append(1e3 * float(np.linalg.norm(state.pen_pos_palm[0] - hand.READY_PEN_POS_PALM)))
    run.wx.append(float(blind.compute_axis_rotation_vector(before, now, DT)[0]))
    run.command.append(command)
    run.waiting.append(waiting)
    if terminated:
        run.end = "+".join(name for name, flag in env.conditions.items() if flag) or "terminated"
    if render and (run.steps % STRIDE == 0 or terminated):
        capture(env, run)
    return now


def render_options(size: tuple[int, int] | None) -> dict:
    return {} if size is None else {"render_mode": "rgb_array", "render_width": size[0], "render_height": size[1]}


def run_mimic(chain: ch.HubChain, stages: list[Stage], size: tuple[int, int] | None = None, noise_seed: int | None = None) -> Run:
    policy, run = load_flashsac_policy(ROOT / MIMIC), Run(MIMIC)
    with tempfile.TemporaryDirectory(prefix="sweep30s_") as scratch:
        hub.write_library(Path(scratch), {chain.clip.name: chain}, "cradle_chain")
        env = hub.make_env(scratch, chain.clip.name, obs_noise=noise_seed is not None, show_ghost_target=True, **render_options(size))
        obs, _ = env.reset(seed=noise_seed or 0)
        axis = env.get_state().pen_axis_palm[0].copy()
        if size:
            capture(env, run)
        for step in range(STEPS):
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            command = stages[stage_at(stages, step)].command(None)
            axis = finish_step(env, run, axis, command, False, terminated, size is not None)
            if terminated or truncated:
                break
        env.close()
    return run


def run_blind(
    checkpoint: str, stages: list[Stage], clamp: float | None, mode: str, size: tuple[int, int] | None = None, noise_seed: int | None = None
) -> Run:
    """From the ready grasp. ``noise_seed`` adds the sensor noise of training and moves the pen by up to 1 mm and 0.02 rad."""
    policy, run = load_flashsac_policy(ROOT / checkpoint), Run(checkpoint, clamp, mode)
    noise = {} if noise_seed is None else {"obs_noise": True, "pos_jitter_m": 0.001, "yaw_jitter_rad": 0.02}
    first = (stages[0].command(clamp), 0.0, 0.0)
    env = blind_eval.make_env(blind_eval.PLAY_ENV, horizon=STEPS + 1, fixed_omega_cmd=first, **noise, **render_options(size))
    if env.options.actor_obs_dim != blind.BLIND_ACTOR_DEFAULT_OBS_DIM or env.obs_noise != (noise_seed is not None):
        raise ValueError("Not the Blind task that this comparison is about")
    env.show_spin_axis = True
    obs, _ = env.reset(seed=noise_seed or 0)
    axis = env.get_state().pen_axis_palm[0].copy()
    if size:
        capture(env, run)
    starts = {stage.start: stage for stage in stages[1:]}
    for step in range(STEPS):
        if step in starts:
            command = (starts[step].command(clamp), 0.0, 0.0)
            if mode == "gated":
                env.set_omega_cmd(command)
            else:
                env.fixed_omega_cmd = command
                env.request_omega_cmd(command, via_cradle=False)
            obs = env._observe()
        told, waiting = float(env.omega_cmd_palm[0]), bool(env.commands.bridging[0] and np.any(env.commands.pending_omega_cmd_palm[0]))
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        axis = finish_step(env, run, axis, told, waiting, terminated, size is not None)
        if terminated:
            break
        if truncated:
            raise RuntimeError("The episode is shorter than the sweep")
    env.close()
    return run


# --- Metrics --------------------------------------------------------------------------------------------
def signed_rev(run: Run, stages: list[Stage], stop: int | None = None) -> np.ndarray:
    """Turns about the palm normal so far, counted positive in the direction that the timeline asks for at that step.

    The cradle asks for none, so nothing counts there.
    """
    directions = np.array([np.sign(stages[stage_at(stages, k)].clip_omega_palm[0]) for k in range(run.steps)])
    return np.cumsum(np.array(run.wx) * directions * DT / math.tau)[:stop]


def score(run: Run, stages: list[Stage]) -> dict:
    net, rows = signed_rev(run, stages), []
    for stage in stages:
        last = min(stage.end, run.steps)
        row = {"label": stage.label, "motion": stage.motion, "start_step": stage.start, "end_step": stage.end,
               "omega_cmd_x_rad_s": stage.command(run.clamp)}  # fmt: skip
        if last <= stage.start:
            rows.append(row | {"outcome": "not reached"})
            continue
        part = slice(stage.start, last)
        outcome = "completed" if last == stage.end and not (run.dropped and run.steps == stage.end) else "dropped"
        row |= {"outcome": outcome, "steps": last - stage.start, "mean_wx_rad_s": float(np.mean(run.wx[part])), "mean_pen_offset_mm": float(np.mean(run.offset_mm[part]))}
        row["signed_net_rev"] = float(net[last - 1] - (net[stage.start - 1] if stage.start else 0.0))
        asked = abs(row["omega_cmd_x_rad_s"]) * (last - stage.start) * DT / math.tau
        if asked:
            row["turn_share_of_command"] = row["signed_net_rev"] / asked
        row["steps_waiting_for_gate"] = int(sum(run.waiting[part]))
        rows.append(row)
    spins = [r for r in rows if r["motion"] != ch.PALM_CRADLE_HUB_CLIP]
    # The reference turns this far. A pen that is merely held survives too, so survival alone would say little.
    asked = sum(abs(r["omega_cmd_x_rad_s"]) * (r["end_step"] - r["start_step"]) for r in spins) * DT / math.tau
    return {
        "checkpoint": run.checkpoint, "clamp_rad_s": run.clamp, "command_mode": run.mode, "end": run.end,
        "survived": not run.dropped, "steps": run.steps, "horizon": STEPS, "survived_s": run.steps * DT,
        "signed_net_rev": float(net[-1]), "commanded_rev_over_full_sweep": asked,
        "path_rev_about_palm_normal": float(np.abs(run.wx).sum() * DT / math.tau),
        "spins_completed": sum(r["outcome"] == "completed" for r in spins), "spins_total": len(spins), "segments": rows,
    }  # fmt: skip


def _search_job(job: tuple) -> dict:
    checkpoint, stages, clamp, mode, seed = job
    return score(run_blind(checkpoint, stages, clamp, mode, noise_seed=seed), stages) | {"noise_seed": seed}


def search(executor: ProcessPoolExecutor, stages: list[Stage]) -> list[Future]:
    jobs = [(c, stages, clamp, mode, None) for c in (*DAGGER, *RLPD) for clamp in CLAMPS for mode in MODES]
    return [executor.submit(_search_job, job) for job in jobs]


def _noise_job(job: tuple) -> dict:
    checkpoint, chain, stages, clamp, mode, seed = job
    if checkpoint == MIMIC:
        return score(run_mimic(chain, stages, noise_seed=seed), stages)
    return score(run_blind(checkpoint, stages, clamp, mode, noise_seed=seed), stages)


def noise_jobs(executor: ProcessPoolExecutor, chain: ch.HubChain, stages: list[Stage], clamp: float | None, mode: str, seeds: int) -> list[Future]:
    """The sweep of the video again with sensor noise for every checkpoint, to see how much one clean run says."""
    return [executor.submit(_noise_job, (name, chain, stages, clamp, mode, 100 + s)) for name in PLAYED for s in range(seeds)]


def summarize_noise(rows: list[dict], seeds: int) -> dict[str, dict]:
    result = {}
    for index, name in enumerate(PLAYED):
        mine = rows[index * seeds : (index + 1) * seeds]
        turns = [[seg.get("signed_net_rev", 0.0) for seg in r["segments"] if seg["motion"] != ch.PALM_CRADLE_HUB_CLIP] for r in mine]
        result[name] = {
            "runs": seeds, "survived": sum(r["survived"] for r in mine), "median_survived_s": float(np.median([r["survived_s"] for r in mine])),
            "mean_signed_net_rev": float(np.mean([r["signed_net_rev"] for r in mine])),
            "mean_signed_net_rev_per_spin": np.mean(turns, axis=0).tolist(), "survived_steps": [r["steps"] for r in mine],
        }  # fmt: skip
    return result


def print_scores(rows: list[dict]) -> None:
    for r in rows:
        turns = " ".join(f"{s.get('signed_net_rev', float('nan')):+5.2f}" for s in r["segments"] if s["motion"] != ch.PALM_CRADLE_HUB_CLIP)
        waits = sum(s.get("steps_waiting_for_gate", 0) for s in r["segments"])
        print(f"{r['checkpoint'][-26:]:26s} clamp {r['clamp_rad_s']!s:>4s} {r['command_mode']:9s} {r['steps']:4d}/{STEPS} net {r['signed_net_rev']:+6.2f} "
              f"of {r['commanded_rev_over_full_sweep']:5.2f} [{turns}] waited {waits:4d} {r['end']}", flush=True)  # fmt: skip


# --- Video ----------------------------------------------------------------------------------------------
VIEW = (630, 420)
HEADER, TITLE, HUD = 100, 40, 100
INK, PANEL, TEXT, MUTED = (11, 15, 22), (20, 27, 38), (242, 246, 252), (160, 174, 192)
RED, AMBER, GREEN, SLATE = (220, 60, 60), (217, 140, 20), (22, 163, 106), (71, 85, 105)
CCW_COLOR, CW_COLOR = (22, 116, 150), (168, 98, 24)  # The arrow of the spin axis has the same hues.
STALL_WINDOW, STALL_SHARE = 50, 0.2  # A pen that turned less than this share of the command in the last second is stuck.


@dataclass
class Column:
    title: str
    color: tuple[int, int, int]
    views: tuple[str, str]
    note: str
    run: Run  # Without frames, which lie in ``frames_path``.
    net: np.ndarray
    smooth_wx: np.ndarray
    frames_path: str

    def status(self, step: int, stages: list[Stage]) -> tuple[str, tuple[int, int, int]]:
        run = self.run
        if run.dropped and step >= run.steps:
            return "DROPPED", RED
        stage = stages[stage_at(stages, step)]
        if stage.motion == ch.PALM_CRADLE_HUB_CLIP:
            return "HOLD", AMBER
        if step - stage.start >= STALL_WINDOW:
            turned = self.net[step - 1] - self.net[step - 1 - STALL_WINDOW]
            if turned < STALL_SHARE * abs(run.command[step - 1]) * STALL_WINDOW * DT / math.tau:
                return "STALLED", RED
        return "SPINNING", GREEN


def fitted(draw: ImageDraw.ImageDraw, text: str, width: float, size: int, style: str = "bold"):
    while size > 9 and draw.textlength(text, font=_load_font(size, style)) > width:
        size -= 1
    return _load_font(size, style)


def label(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, size: int, fill=TEXT, style: str = "bold", anchor: str = "mm") -> None:
    x0, y0, x1, y1 = box
    x = {"l": x0, "m": (x0 + x1) / 2, "r": x1}[anchor[0]]
    draw.text((x, (y0 + y1) / 2), text, fill=fill, font=fitted(draw, text, x1 - x0, size, style), anchor=anchor)


def draw_header(draw: ImageDraw.ImageDraw, width: int, step: int, stages: list[Stage], title: str) -> None:
    stage = stages[stage_at(stages, step)]
    draw.rectangle((0, 0, width, HEADER), fill=INK)
    label(draw, (16, 6, int(0.55 * width), 50), title, 27, anchor="lm")
    label(draw, (int(0.57 * width), 6, width - 16, 50), f"t = {step * DT:05.2f} / {STEPS * DT:.1f} s   |   Stage: {stage.label}", 25, fill=(125, 211, 252), anchor="rm")
    x_of = lambda k: 16 + (width - 32) * k / STEPS
    for item in stages:
        spin = item.clip_omega_palm[0]
        color = SLATE if not spin else CCW_COLOR if spin > 0 else CW_COLOR
        box = (int(x_of(item.start)) + 1, 56, int(x_of(item.end)) - 1, 86)
        current = item is stage
        draw.rectangle(box, fill=color if current else tuple(int(0.45 * c) for c in color))
        label(draw, (box[0] + 3, box[1], box[2] - 3, box[3]), item.label if spin else "Hold", 15, fill=TEXT if current else MUTED)
    draw.rectangle((16, 90, width - 16, 95), fill=PANEL)
    draw.rectangle((16, 90, max(17, int(x_of(step))), 95), fill=(125, 211, 252))


def draw_hud(draw: ImageDraw.ImageDraw, x: int, y: int, width: int, column: Column, step: int, stages: list[Stage]) -> None:
    run = column.run
    over = run.dropped and step >= run.steps
    seen = min(step, run.steps)
    command = 0.0 if over else run.command[min(step, run.steps - 1)]
    status, color = column.status(step, stages)
    draw.rectangle((x, y, x + width, y + HUD), fill=PANEL)
    cells = (
        ("cmd \u03c9x (rad/s)", "--" if over else f"{command:+.2f}"),
        ("actual \u03c9x (rad/s)", "--" if over or not seen else f"{column.smooth_wx[seen - 1]:+.2f}"),
        ("NET rev along cmd", f"{column.net[seen - 1] if seen else 0.0:+.2f}"),
    )
    cell = width // 4
    for index, (name, value) in enumerate(cells):
        left = x + index * cell
        label(draw, (left + 8, y + 6, left + cell - 4, y + 26), name, 15, fill=MUTED, style="regular")
        label(draw, (left + 8, y + 28, left + cell - 4, y + 62), value, 27, style="mono")
    pill = (x + 3 * cell + 6, y + 14, x + width - 10, y + 56)
    draw.rounded_rectangle(pill, radius=8, fill=color)
    label(draw, (pill[0] + 5, pill[1], pill[2] - 5, pill[3]), status, 18)
    draw.line((x + 10, y + 68, x + width - 10, y + 68), fill=SLATE)
    label(draw, (x + 12, y + 72, x + width - 12, y + 96), column.note, 15, fill=MUTED, style="regular")


def draw_column(image: Image.Image, frames: np.ndarray, x: int, column: Column, step: int, stages: list[Stage], wide: bool) -> None:
    """Closeup above the top view, or beside it if ``wide``."""
    (w, h), run = VIEW, column.run
    width = 2 * w if wide else w
    views = np.asarray(frames[min(step // STRIDE, len(frames) - 1)])
    over = run.dropped and step >= run.steps
    if over:  # The frame stays recognizable, but does not look like a pen that is held.
        gray = views.mean(axis=-1, keepdims=True)
        views = (0.6 * (0.45 * views + 0.55 * gray) + 0.4 * np.array((70, 14, 18))).astype(np.uint8)
    draw, top = ImageDraw.Draw(image), HEADER + TITLE
    draw.rectangle((x, HEADER, x + width, top), fill=column.color)
    label(draw, (x + 14, HEADER, x + width - 14, top), column.title, 23, anchor="lm")
    for index, name in enumerate(column.views):
        left, y = (x + index * w, top) if wide else (x, top + index * h)
        image.paste(Image.fromarray(views[index]), (left, y))
        span = draw.textlength(name, font=_load_font(15, "regular"))
        draw.rectangle((left + 8, y + 8, left + 24 + span, y + 32), fill=INK)
        label(draw, (left + 16, y + 8, left + 20 + int(span), y + 32), name, 15, style="regular", anchor="lm")
    bottom = top + (h if wide else 2 * h)
    draw.line((x + w, top, x + w, bottom) if wide else (x, top + h, x + w, top + h), fill=INK, width=2)
    if over:
        box = (x + width // 2 - 260, top + 44, x + width // 2 + 260, top + 124)  # Below the tags, above the hand.
        patch = image.crop(box)
        image.paste(Image.blend(patch, Image.new("RGB", patch.size, (200, 24, 32)), 0.72), box[:2])
        draw.rectangle(box, outline=(254, 202, 202), width=2)
        label(draw, (box[0] + 12, box[1], box[2] - 12, box[3]), f"DROPPED @ t={run.steps * DT:.1f}s (step {run.steps})", 30)
    draw_hud(draw, x, bottom, width, column, step, stages)


def encode(path: Path, columns: list[Column], stages: list[Stage]) -> dict:
    wide = len(columns) == 1
    width = 2 * VIEW[0] if wide else len(columns) * VIEW[0]
    height = HEADER + TITLE + HUD + VIEW[1] * (1 if wide else 2)
    title = "ALLEX Pen-Spinning \u2014 Same 30s Hold-Transition All-Motion Sweep"
    frames = [np.load(column.frames_path, mmap_mode="r") for column in columns]
    made = Path(columns[0].frames_path).with_name(path.name)
    with imageio.get_writer(
        str(made), fps=round(1 / (STRIDE * DT)), codec="libx264", pixelformat="yuv420p", quality=None, macro_block_size=None,
        output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    ) as writer:  # fmt: skip
        for step in range(0, STEPS + 1, STRIDE):
            image = Image.new("RGB", (width, height), INK)
            draw_header(ImageDraw.Draw(image), width, step, stages, title)
            for index, column in enumerate(columns):
                draw_column(image, frames[index], index * VIEW[0], column, step, stages, wide)
            for index in range(1, len(columns)):
                ImageDraw.Draw(image).line((index * VIEW[0], HEADER, index * VIEW[0], height), fill=INK, width=4)
            writer.append_data(np.asarray(image))
    count, wanted = 0, STEPS // STRIDE + 1
    with imageio.get_reader(str(made)) as reader:
        for frame in reader:
            if frame.shape != (height, width, 3):
                raise RuntimeError(f"{path.name}: frame {count} has shape {frame.shape}")
            count += 1
    if count != wanted:
        raise RuntimeError(f"{path.name}: {count} frames decode, expected {wanted}")
    shutil.copyfile(made, path)
    return {"path": hub.relative(path), "frames_decoded": count, "fps": 25, "width": width, "height": height, "bytes": path.stat().st_size}


def record(chain: ch.HubChain, stages: list[Stage], clamp: float | None, mode: str, job: tuple[str, str]) -> Run:
    """One rollout with its images. They go to a file, because they are too large to send between processes."""
    checkpoint, frames_path = job
    run = run_mimic(chain, stages, VIEW) if checkpoint == MIMIC else run_blind(checkpoint, stages, clamp, mode, VIEW)
    np.save(frames_path, np.stack(run.frames))
    run.frames = []
    return run


def make_column(kind: str, run: Run, stages: list[Stage], noise: dict, frames_path: str) -> Column:
    title, color, privileges = {
        "mimic": ("1. Mimic (Privileged 15M)", (37, 99, 235), "sees pen pose + reference clip"),
        "dagger": ("2. DAgger (Blind 801D)", (180, 95, 6), "joint sensing + spin command only"),
        "rlpd": ("3. RLPD (Blind 801D + Control)", (4, 120, 87), "joint sensing + spin command only"),
    }[kind]
    smooth, alpha, value = [], blind.BlindRewardSpec().omega_ema_alpha, 0.0
    for wx in run.wx:
        value += alpha * (wx - value)
        smooth.append(value)
    note = f"{privileges}  |  with sensor noise: {noise['survived']}/{noise['runs']} runs keep the pen for 30 s"
    marker = "green: reference pen" if kind == "mimic" else "arrow: commanded spin axis"
    return Column(title, color, (f"closeup  ({marker})", "top view"), note, run, signed_rev(run, stages), np.array(smooth), frames_path)


def best_of(rows: list[dict], checkpoints: tuple[str, ...], clamp: float | None, mode: str) -> dict:
    """The checkpoint that keeps the pen longest under the commands of the video, then the one that turns it further."""
    usable = [r for r in rows if r["checkpoint"] in checkpoints and (r["clamp_rad_s"], r["command_mode"]) == (clamp, mode)]
    return max(usable, key=lambda r: (r["steps"], r["signed_net_rev"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search-only", action="store_true", help="score the candidates and stop")
    parser.add_argument("--clamp", type=float, choices=[c for c in CLAMPS if c], help="speed limit (rad/s) of both students (default: none)")
    parser.add_argument("--mode", choices=MODES, default="timed", help="how the students get their commands")
    parser.add_argument("--noise-seeds", type=int, default=20, help="runs with sensor noise per checkpoint")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=VIDEOS)
    args = parser.parse_args()
    chain, stages = build_timeline()
    for stage in stages:
        print(f"{stage.start:5d}-{stage.end:<5d} {stage.label:22s} clip spin {np.round(stage.clip_omega_palm, 2)}")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sweep30s_") as scratch, ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as executor:
        searched = search(executor, stages)
        noisy = [] if args.search_only else noise_jobs(executor, chain, stages, args.clamp, args.mode, args.noise_seeds)
        rows = [future.result() for future in searched]
        print_scores(rows)
        if args.search_only:
            return 0
        chosen = {"mimic": MIMIC, "dagger": best_of(rows, DAGGER, args.clamp, args.mode)["checkpoint"], "rlpd": best_of(rows, RLPD, args.clamp, args.mode)["checkpoint"]}
        paths = {kind: str(Path(scratch) / f"{kind}.npy") for kind in chosen}
        runs = dict(zip(chosen, executor.map(partial(record, chain, stages, args.clamp, args.mode), [(chosen[k], paths[k]) for k in chosen]), strict=True))
        if runs["mimic"].dropped:
            print(f"The teacher failed at step {runs['mimic'].steps}, so there is no reference to compare with")
            return 1
        noise = summarize_noise([future.result() for future in noisy], args.noise_seeds)
        for name, row in noise.items():
            print(f"{name}: {row['survived']}/{row['runs']} with noise, median {row['median_survived_s']:.1f} s, net {row['mean_signed_net_rev']:+.2f}", flush=True)
        columns = {kind: make_column(kind, run, stages, noise[run.checkpoint], paths[kind]) for kind, run in runs.items()}
        targets = [(output / f"sweep30s_{i}_{kind}.mp4", [columns[kind]]) for i, kind in enumerate(columns, 1)]
        targets.append((output / f"{NAME}.mp4", list(columns.values())))
        videos = list(executor.map(encode, [t[0] for t in targets], [t[1] for t in targets], [stages] * len(targets)))
    panels = {kind: score(run, stages) | {"stalled_s": sum(columns[kind].status(k, stages)[0] == "STALLED" for k in range(1, run.steps)) * DT} for kind, run in runs.items()}
    print_scores(list(panels.values()))
    content = {
        "horizon_steps": STEPS, "control_dt": DT, "spokes": SPOKES, "dwell_frames": hub.DWELL_FRAMES,
        "student_commands": {
            "clamp_rad_s": args.clamp, "mode": args.mode, "form": "(wx, 0, 0) rad/s in the palm frame, wx = mean spin of the clip about the palm normal",
            "cradle_gate": "bypassed, so that all panels change stage together" if args.mode == "timed" else "live, a spin starts once the hold is verified",
        },
        "definitions": {
            "signed_net_rev": "turns about the palm normal, positive in the commanded direction; 0 is counted during holds",
            "wx": "finite difference of the pen axis over one control step; the video smooths it like the reward does",
            "stalled": f"under {STALL_SHARE:.0%} of the commanded turn in the last {STALL_WINDOW * DT:.0f} s of a spin stage",
            "clean_run": "no sensor noise, exact ready grasp; the video shows this single run",
            "noise_check": "sensor noise of training; students also start with up to 1 mm and 0.02 rad pen displacement",
            "mimic_limits": "the teacher also ends when the pen strays from the reference, the students only when they lose it",
        },
        "timeline": [asdict(stage) | {"omega_cmd_x_rad_s": stage.command(args.clamp)} for stage in stages],
        "panels": panels, "noise_check": noise, "all_candidates": rows, "videos": videos,
    }  # fmt: skip
    (output / f"{NAME}_metrics.json").write_text(json.dumps(content, indent=2) + "\n")
    for video in videos:
        print(video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
