#!/usr/bin/env python3
"""Render a 30-second HD demo of ALLEX's 100% Blind Control Loop (Proprio Actor + Joint-Only Hold Gate).

Screens 10 noisy seeds (0..9) on a scripted 30 s (1,500-step) bidirectional + continuous-ramp sequence
on ``AllexPenSpin-BlindCradleHub-Gym-v0`` with real-hardware sensor noise enabled, then renders a
1600x900 @ 25 fps H.264 (yuv420p) video for seed 0 (or the lowest surviving seed) using CPU-only
MuJoCo with Mesa software EGL.

Usage:
    python scripts/render_blind_hold_gate_video.py
    python scripts/render_blind_hold_gate_video.py --stills /tmp/stills
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

# CPU-only + Mesa software EGL must be configured BEFORE importing MuJoCo or JAX.
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    JAX_PLATFORMS="cpu",
    MUJOCO_GL="egl",
    LIBGL_ALWAYS_SOFTWARE="1",
    EGL_PLATFORM="surfaceless",
    __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gymnasium as gym
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.core import blind_spec as blind
from allex_pen_spin.registration import register_all
from allex_pen_spin.viz.eval_policy import load_flashsac_policy

# --- Task & Video Constants -----------------------------------------------------------------------
ENV_ID = "AllexPenSpin-BlindCradleHub-Gym-v0"
DEFAULT_CHECKPOINT = ROOT / "runs/blind_rlpd"
DEFAULT_OUTPUT = ROOT / "docs/videos/allex_blind_hold_gate_30s.mp4"

W, H = 1600, 900
FPS = 25
DT = 0.02
HORIZON = 1500
STRIDE = 2  # Render every 2nd control step -> 750 frames at 25 fps = 30.00 s real-time.
TOTAL_FRAMES = HORIZON // STRIDE
SPINNING_EPS = 0.1
SCREEN_SEEDS = tuple(range(10))

# Scripted 30 s sequence: (display_name, target_wx_rad_s, dwell_steps_or_None_until_horizon, is_ramp)
@dataclass(frozen=True)
class StageSpec:
    index: int
    label: str
    active_label: str
    target_wx: float
    dwell: int | None
    kind: str  # "start", "ramp", "reversal"


STAGES: tuple[StageSpec, ...] = (
    StageSpec(1, "Start CCW +1.6 rad/s", "Start CCW +1.6 rad/s", +1.6, 160, "start"),
    StageSpec(2, "Same-Dir Ramp +1.6 → +3.5 (0 Hold stop)", "Same-Dir Ramp +1.6 → +3.5 (0 Hold stop)", +3.5, 170, "ramp"),
    StageSpec(3, "Hold Reversal → CW −2.5 rad/s", "Spin CW −2.5 rad/s (post-Hold)", -2.5, 180, "reversal"),
    StageSpec(4, "Same-Dir Ramp −2.5 → −4.0 (0 Hold stop)", "Same-Dir Ramp −2.5 → −4.0 (0 Hold stop)", -4.0, 180, "ramp"),
    StageSpec(5, "Hold Reversal → CCW +2.5 rad/s", "Spin CCW +2.5 rad/s (post-Hold)", +2.5, 180, "reversal"),
    StageSpec(6, "Hold Reversal → CW −1.6 rad/s", "Spin CW −1.6 rad/s (post-Hold)", -1.6, 180, "reversal"),
    StageSpec(7, "Hold Reversal → CCW +3.2 rad/s", "Spin CCW +3.2 rad/s (post-Hold)", +3.2, None, "reversal"),
)

# Strict on-screen text hygiene check.
_FORBIDDEN_ON_SCREEN = re.compile(r"(cradle|\bv[1-6][a-z]?\b|_clean)", re.IGNORECASE)

# --- Layout Geometry (1600x900) -------------------------------------------------------------------
HEADER_H = 84
ROW1_H = 46

CAM_W, CAM_H = 776, 448
CAM_Y0 = 92
CAM_LEFT_X0 = 16
CAM_RIGHT_X0 = 808

CARD_Y0, CARD_Y1 = 548, 888
CARD_LEFT = (16, CARD_Y0, 792, CARD_Y1)
CARD_RIGHT = (808, CARD_Y0, 1584, CARD_Y1)

LEFT_PLOT = (68, 616, 772, 836)    # 704 x 220
RIGHT_PLOT = (862, 616, 1528, 792)  # 666 x 176

# Plot axis ranges
WX_MIN, WX_MAX = -5.0, 5.0
VEL_MIN, VEL_MAX = 0.0, 25.0
TAU_MIN, TAU_MAX = 0.0, 2.0

# --- Dark Studio Palette --------------------------------------------------------------------------
BG = (13, 17, 23)
HEADER_BG = (19, 24, 34)
SUBBAR_BG = (15, 20, 29)
CARD_BG = (21, 27, 37)
CARD_EDGE = (44, 54, 71)
PLOT_BG = (14, 19, 27)
GRID = (34, 43, 58)
ZERO_LINE = (76, 91, 114)
TRACK = (32, 40, 54)

INK = (242, 245, 250)
SOFT = (182, 193, 210)
MUTED = (128, 141, 162)

CCW_PILL = (37, 99, 235)
CCW_LINE = (96, 165, 250)
CW_PILL = (217, 89, 38)
CW_LINE = (251, 146, 60)

AMBER_PILL = (202, 116, 8)
AMBER = (245, 158, 11)
AMBER_BAND = (58, 42, 18)

EMERALD_PILL = (5, 150, 105)
EMERALD = (16, 185, 129)
EMERALD_BRIGHT = (52, 211, 153)
EMERALD_BAND = (15, 56, 44)

CYAN = (56, 189, 248)
VIOLET = (192, 132, 252)
CMD_COLOR = (226, 232, 240)
MINT_RAMP = (94, 234, 212)


# --- Typography Helpers ---------------------------------------------------------------------------
FONT_UBUNTU = "/usr/share/fonts/truetype/ubuntu/Ubuntu-{}.ttf"
FONT_DEJAVU = {
    "R": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "M": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "B": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "MONO": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "MONOB": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
}
_USE_DEJAVU_CHARS = set("→↔≤≥‖₂ωτ−·✓✕\u0307")


@cache
def _font(size: int, style: str = "R") -> ImageFont.FreeTypeFont:
    if style in ("MONO", "MONOB"):
        return ImageFont.truetype(FONT_DEJAVU[style], size)
    if style.startswith("DJ_"):
        return ImageFont.truetype(FONT_DEJAVU[style[3:]], size)
    return ImageFont.truetype(FONT_UBUNTU.format(style), size)


def _assert_clean_label(value: str) -> None:
    if _FORBIDDEN_ON_SCREEN.search(value):
        raise ValueError(f"Forbidden on-screen label detected: {value!r}")


def _resolve_font(value: str, size: int, style: str) -> ImageFont.FreeTypeFont:
    if style in ("MONO", "MONOB") or style.startswith("DJ_"):
        return _font(size, style)
    if any(ch in _USE_DEJAVU_CHARS for ch in value):
        return _font(size, f"DJ_{style}")
    return _font(size, style)


def text_width(value: str, size: int, style: str = "R") -> float:
    return float(_resolve_font(value, size, style).getlength(value))


def draw_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    value: str,
    size: int,
    color: tuple[int, ...],
    style: str = "R",
    align: str = "l",
    fit: float | None = None,
) -> float:
    """Draw single-line vertically centered text at ``xy``. Enforces label hygiene and optional max width."""
    _assert_clean_label(value)
    face = _resolve_font(value, size, style)
    length = float(face.getlength(value))
    if fit is not None and length > fit:
        raise ValueError(f"Text {value!r} width {length:.1f} px exceeds fit={fit:.1f} px")
    anchor = {"l": "lm", "m": "mm", "r": "rm"}[align]
    draw.text(xy, value, font=face, fill=color, anchor=anchor)
    x0 = xy[0] - {"l": 0.0, "m": length / 2.0, "r": length}[align]
    return x0 + length


def draw_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    value: str,
    fill: tuple[int, ...],
    text_color: tuple[int, ...] = (255, 255, 255),
    size: int = 15,
    style: str = "B",
    outline: tuple[int, ...] | None = None,
    radius: float | None = None,
) -> None:
    _assert_clean_label(value)
    x0, y0, x1, y1 = box
    r = (y1 - y0) / 2.0 if radius is None else radius
    draw.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=1 if outline else 0)
    draw_text(draw, ((x0 + x1) / 2.0, (y0 + y1) / 2.0), value, size, text_color, style=style, align="m", fit=(x1 - x0) - 8)


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", "\u2212")


def mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b, strict=True))


# --- Environment & Rollout ------------------------------------------------------------------------
def make_env(*, render: bool = False):
    register_all("gymnasium")
    timing = replace(blind.DEFAULT_BLIND_TASK.timing, episode_length_s=HORIZON * DT)
    task_spec = replace(blind.DEFAULT_BLIND_TASK, timing=timing)
    kwargs: dict[str, Any] = {
        "disable_env_checker": True,
        "task_spec": task_spec,
        "obs_noise": True,
        "init_grasp_pool": False,
        "pos_jitter_m": 0.001,
        "yaw_jitter_rad": 0.02,
        "fixed_omega_cmd": (STAGES[0].target_wx, 0.0, 0.0),
        "show_spin_axis": False,
    }
    if render:
        kwargs |= {"render_mode": "rgb_array", "render_width": CAM_W, "render_height": CAM_H}
    env = gym.make(ENV_ID, **kwargs).unwrapped
    assert env.obs_noise is True
    assert not env.options.init_grasp_pool
    assert env.commands.spec.cradle_bridge.enabled is True
    return env


def run_sequence(seed: int, checkpoint: Path, *, record_trace: bool = False) -> dict[str, Any]:
    """Run one 1,500-step noisy episode on the exact 7-stage showcase sequence."""
    policy = load_flashsac_policy(checkpoint)
    env = make_env(render=False)
    gate = env.commands.spec.cradle_bridge
    vel_sl, vel_scale = blind.BLIND_ACTOR_STEP_LAYOUT["joint_vel"]
    tau_sl, tau_scale = blind.BLIND_ACTOR_STEP_LAYOUT["motor_torque_norm"]

    obs, _ = env.reset(seed=seed)
    axis = env._episode.state.pen_axis_palm[0].copy()

    stage_idx = 0
    stage_active_start = 0
    waiting_release = False
    hold_start_step: int | None = None
    ramp_hold_stops = 0
    net_rev_total = 0.0
    end_reason = "horizon"
    terminated = False

    # Per-segment accounting
    segments: list[dict[str, Any]] = [
        {
            "stage": STAGES[0].index,
            "label": STAGES[0].label,
            "kind": STAGES[0].kind,
            "target_wx": STAGES[0].target_wx,
            "hold_start_step": None,
            "hold_release_step": None,
            "hold_wait_steps": 0,
            "hold_wait_s": 0.0,
            "braking_steps": 0,
            "climbing_steps": 0,
            "pen_omega_ema_norm_at_release": None,
            "pen_omega_perp_norm_at_release": None,
            "pen_wx_ema_at_release": None,
            "vel_l2_at_release": None,
            "tau_l2_at_release": None,
            "pen_offset_mm_at_release": None,
            "spin_start_step": 0,
            "spin_end_step": 0,
            "spin_steps": 0,
            "net_rev_along_cmd": 0.0,
            "signed_wx_rev": 0.0,
            "wx_inst_sum": 0.0,
            "wx_ema_sum": 0.0,
            "max_pen_offset_mm": 0.0,
        }
    ]
    ramp_steps: list[tuple[int, float, float]] = []
    hold_windows: list[dict[str, Any]] = []

    # Optional full-resolution telemetry + sampled qpos for rendering
    trace_rows: list[tuple[float, float, float, float, int, int, int, float, int, float, int]] = []
    qpos_samples: list[np.ndarray] = []

    for step in range(HORIZON):
        spec = STAGES[stage_idx]
        if not waiting_release and spec.dwell is not None and (step - stage_active_start) >= spec.dwell:
            prev_wx = float(env.omega_cmd_palm[0])
            segments[-1]["spin_end_step"] = step
            stage_idx += 1
            nxt = STAGES[stage_idx]
            env.request_omega_cmd((nxt.target_wx, 0.0, 0.0), via_cradle=True)
            obs = env._observe()
            seg: dict[str, Any] = {
                "stage": nxt.index,
                "label": nxt.label,
                "kind": nxt.kind,
                "target_wx": nxt.target_wx,
                "hold_start_step": None,
                "hold_release_step": None,
                "hold_wait_steps": 0,
                "hold_wait_s": 0.0,
                "braking_steps": 0,
                "climbing_steps": 0,
                "pen_omega_ema_norm_at_release": None,
                "pen_omega_perp_norm_at_release": None,
                "pen_wx_ema_at_release": None,
                "vel_l2_at_release": None,
                "tau_l2_at_release": None,
                "pen_offset_mm_at_release": None,
                "spin_start_step": step,
                "spin_end_step": step,
                "spin_steps": 0,
                "net_rev_along_cmd": 0.0,
                "signed_wx_rev": 0.0,
                "wx_inst_sum": 0.0,
                "wx_ema_sum": 0.0,
                "max_pen_offset_mm": 0.0,
            }
            if bool(env.commands.bridging[0]):
                if prev_wx * nxt.target_wx > 0:
                    ramp_hold_stops += 1
                waiting_release = True
                hold_start_step = step
                seg["hold_start_step"] = step
                hold_windows.append({"id": len(hold_windows) + 1, "start": step, "release": None, "target_wx": nxt.target_wx})
            else:
                if prev_wx * nxt.target_wx < 0:
                    raise RuntimeError("Direction reversal bypassed the blind Hold gate")
                stage_active_start = step
                ramp_steps.append((step, prev_wx, nxt.target_wx))
            segments.append(seg)

        cmd_exec = env.omega_cmd_palm.copy()
        bridging_exec = bool(env.commands.bridging[0])
        pending_wx = float(env.commands.pending_omega_cmd_palm[0, 0]) if bridging_exec else float(cmd_exec[0])
        bridges_before = int(env.commands.bridges_completed[0])

        obs, _, terminated, truncated, _ = env.step(policy(obs))
        state = env._episode.state
        now = state.pen_axis_palm[0]
        omega_inst = blind.compute_axis_rotation_vector(axis, now, DT)
        axis = now.copy()

        # Exact 60D noisy actor sensor frame that the blind Hold gate just evaluated.
        frame_60 = env.history.read()[0, -1].astype(np.float64)
        vel_l2 = float(np.linalg.norm(frame_60[vel_sl] / vel_scale))
        tau_l2 = float(np.linalg.norm(frame_60[tau_sl] / tau_scale))
        wx_ema = float(env._episode.omega_ema_palm[0])
        offset_mm = 1000.0 * float(np.linalg.norm(state.pen_pos_palm[0] - hand.READY_PEN_POS_PALM))

        cmd_speed = float(np.linalg.norm(cmd_exec))
        cur_seg = segments[-1]
        if cmd_speed > SPINNING_EPS:
            d_net = float(omega_inst @ cmd_exec) / cmd_speed * DT / math.tau
            net_rev_total += d_net
            cur_seg["net_rev_along_cmd"] += d_net
            cur_seg["signed_wx_rev"] += float(omega_inst[0]) * DT / math.tau
            cur_seg["wx_inst_sum"] += float(omega_inst[0])
            cur_seg["wx_ema_sum"] += wx_ema
            cur_seg["spin_steps"] += 1
            cur_seg["spin_end_step"] = step + 1
            cur_seg["max_pen_offset_mm"] = max(cur_seg["max_pen_offset_mm"], offset_mm)

        bridges_after = int(env.commands.bridges_completed[0])
        just_released = False
        if waiting_release and bridges_after > bridges_before:
            just_released = True
            streak_display = gate.min_hold_steps
            waiting_release = False
            assert hold_start_step is not None
            wait_steps = (step + 1) - hold_start_step
            omega_ema_norm = float(np.linalg.norm(state.pen_omega_ema_palm[0]))
            omega_perp_norm = float(np.linalg.norm(blind.compute_transverse_ang_vel(state.pen_ang_vel_palm[0], now)))
            cur_seg["hold_release_step"] = step + 1
            cur_seg["hold_wait_steps"] = wait_steps
            cur_seg["hold_wait_s"] = wait_steps * DT
            cur_seg["climbing_steps"] += 1
            cur_seg["pen_omega_ema_norm_at_release"] = omega_ema_norm
            cur_seg["pen_omega_perp_norm_at_release"] = omega_perp_norm
            cur_seg["pen_wx_ema_at_release"] = wx_ema
            cur_seg["vel_l2_at_release"] = vel_l2
            cur_seg["tau_l2_at_release"] = tau_l2
            cur_seg["pen_offset_mm_at_release"] = offset_mm
            cur_seg["spin_start_step"] = step + 1
            hold_windows[-1]["release"] = step + 1
            stage_active_start = step + 1
        elif bridging_exec:
            streak_display = int(env.commands.cradle_streak[0])
            if streak_display == 0:
                cur_seg["braking_steps"] += 1
            else:
                cur_seg["climbing_steps"] += 1
        else:
            streak_display = 0

        if record_trace:
            trace_rows.append(
                (
                    float(cmd_exec[0]),
                    wx_ema,
                    vel_l2,
                    tau_l2,
                    streak_display,
                    int(bridging_exec),
                    bridges_after,
                    net_rev_total,
                    stage_idx,
                    pending_wx,
                    int(just_released),
                )
            )
            if (step + 1) % STRIDE == 0:
                qpos_samples.append(env.data.qpos.copy())

        if terminated or truncated:
            end_reason = next((name for name, flag in env.conditions.items() if flag), "terminated")
            break

    steps_done = step + 1
    bridges_done = int(env.commands.bridges_completed[0])
    passed = (not terminated) and steps_done == HORIZON and bridges_done == 4 and ramp_hold_stops == 0

    for seg in segments:
        n = max(seg["spin_steps"], 1)
        seg["mean_wx_inst_rad_s"] = seg.pop("wx_inst_sum") / n
        seg["mean_wx_ema_rad_s"] = seg.pop("wx_ema_sum") / n
        seg["spin_duration_s"] = seg["spin_steps"] * DT

    env.close()
    result: dict[str, Any] = {
        "seed": seed,
        "passed": passed,
        "steps": steps_done,
        "end": end_reason,
        "bridges_completed": bridges_done,
        "ramp_hold_stops": ramp_hold_stops,
        "net_rev": net_rev_total,
        "segments": segments,
        "ramp_steps": ramp_steps,
        "hold_windows": hold_windows,
        "gate": {
            "min_hold_steps": gate.min_hold_steps,
            "max_joint_vel_l2": gate.max_joint_vel_l2,
            "min_hold_torque_l2": gate.min_hold_torque_l2,
            "static_joint_vel_l2": gate.static_joint_vel_l2,
        },
    }
    if record_trace:
        result["trace"] = np.asarray(trace_rows, dtype=np.float64)
        result["qpos"] = np.asarray(qpos_samples, dtype=np.float64)
    return result


def _screen_worker(job: tuple[int, str]) -> dict[str, Any]:
    seed, ckpt = job
    return run_sequence(seed, Path(ckpt), record_trace=False)


def screen_seeds(checkpoint: Path, workers: int) -> list[dict[str, Any]]:
    n_workers = min(workers, len(SCREEN_SEEDS))
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(_screen_worker, [(s, str(checkpoint)) for s in SCREEN_SEEDS]))


# --- Pre-rendered Antialiased Plot Layers ---------------------------------------------------------
def _draw_dashed_hline(
    draw: ImageDraw.ImageDraw,
    x0: float,
    x1: float,
    y: float,
    color: tuple[int, int, int],
    width: int = 2,
    dash: float = 10.0,
    gap: float = 7.0,
) -> None:
    x = x0
    while x < x1:
        draw.line((x, y, min(x + dash, x1), y), fill=color, width=width)
        x += dash + gap


def _draw_dashed_vline(
    draw: ImageDraw.ImageDraw,
    x: float,
    y0: float,
    y1: float,
    color: tuple[int, int, int],
    width: int = 2,
    dash: float = 7.0,
    gap: float = 6.0,
) -> None:
    y = y0
    while y < y1:
        draw.line((x, y, x, min(y + dash, y1)), fill=color, width=width)
        y += dash + gap


class FrameComposer:
    """Fast, supersampled 1600x900 dashboard composer with zero per-frame plot flicker."""

    def __init__(self, run: dict[str, Any], screen_summary: tuple[int, int]) -> None:
        self.run = run
        self.passed_count, self.screened_count = screen_summary
        self.trace: np.ndarray = run["trace"]  # (1500, 11)
        self.gate = run["gate"]
        self.min_hold = int(self.gate["min_hold_steps"])
        self.max_vel = float(self.gate["max_joint_vel_l2"])
        self.min_tau = float(self.gate["min_hold_torque_l2"])
        self.static_vel = float(self.gate["static_joint_vel_l2"])

        self.base_canvas = self._build_base_canvas()
        self.left_trace_img = self._render_left_traces()
        self.right_trace_img = self._render_right_traces()

    def _left_xy(self, step_1idx: float, wx: float, *, box=LEFT_PLOT, scale: int = 1) -> tuple[float, float]:
        x0, y0, x1, y1 = box
        u = np.clip(step_1idx / HORIZON, 0.0, 1.0)
        v = np.clip((wx - WX_MIN) / (WX_MAX - WX_MIN), 0.0, 1.0)
        return ((x0 + u * (x1 - x0)) * scale, (y1 - v * (y1 - y0)) * scale)

    def _right_vel_xy(self, step_1idx: float, vel: float, *, box=RIGHT_PLOT, scale: int = 1) -> tuple[float, float]:
        x0, y0, x1, y1 = box
        u = np.clip(step_1idx / HORIZON, 0.0, 1.0)
        v = np.clip((vel - VEL_MIN) / (VEL_MAX - VEL_MIN), 0.0, 1.0)
        return ((x0 + u * (x1 - x0)) * scale, (y1 - v * (y1 - y0)) * scale)

    def _right_tau_xy(self, step_1idx: float, tau: float, *, box=RIGHT_PLOT, scale: int = 1) -> tuple[float, float]:
        x0, y0, x1, y1 = box
        u = np.clip(step_1idx / HORIZON, 0.0, 1.0)
        v = np.clip((tau - TAU_MIN) / (TAU_MAX - TAU_MIN), 0.0, 1.0)
        return ((x0 + u * (x1 - x0)) * scale, (y1 - v * (y1 - y0)) * scale)

    def _build_base_canvas(self) -> Image.Image:
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)

        # Header bars
        draw.rectangle((0, 0, W, ROW1_H), fill=HEADER_BG)
        draw.rectangle((0, ROW1_H, W, HEADER_H), fill=SUBBAR_BG)
        draw.line((0, ROW1_H, W, ROW1_H), fill=(31, 39, 53), width=1)
        draw.line((0, HEADER_H, W, HEADER_H), fill=CARD_EDGE, width=1)

        # Title
        draw_text(
            draw,
            (18, ROW1_H / 2),
            "ALLEX Pen Spin — 100% Blind Control Loop (Proprio Actor + Joint-Only Hold Gate)",
            20,
            INK,
            style="B",
            fit=1110,
        )

        # Static Sensor Noise ON badge (to left of dynamic status pill)
        draw_pill(
            draw,
            (1162, 8, 1344, 38),
            "SENSOR NOISE: ON",
            fill=(15, 58, 49),
            text_color=EMERALD_BRIGHT,
            size=13,
            style="B",
            outline=EMERALD,
        )

        # Camera panel frames
        for cx0 in (CAM_LEFT_X0, CAM_RIGHT_X0):
            draw.rectangle((cx0 - 1, CAM_Y0 - 1, cx0 + CAM_W, CAM_Y0 + CAM_H), outline=CARD_EDGE, width=1)

        # Bottom cards
        for box in (CARD_LEFT, CARD_RIGHT):
            draw.rounded_rectangle(box, radius=12, fill=CARD_BG, outline=CARD_EDGE, width=1)

        # --- Left Card Static Chrome ---
        draw_text(draw, (32, 566), "Commanded ωx vs Pen ωx (eval only, rad/s)", 16, INK, style="B", fit=415)
        draw_text(
            draw,
            (32, 591),
            "Pen ωx is ground-truth eval only — never observed by actor or Hold gate",
            12,
            MUTED,
            style="R",
            fit=510,
        )
        # Left card legend (right-aligned on title row)
        lx = 492.0
        draw.line((lx, 566, lx + 16, 566), fill=CMD_COLOR, width=2)
        lx = draw_text(draw, (lx + 21, 566), "Cmd ωx", 12, SOFT, style="M") + 12
        draw.line((lx, 566, lx + 12, 566), fill=CCW_LINE, width=3)
        draw.line((lx + 12, 566, lx + 24, 566), fill=CW_LINE, width=3)
        lx = draw_text(draw, (lx + 29, 566), "Pen ωx (eval only)", 12, SOFT, style="M") + 12
        draw.rectangle((lx, 560, lx + 6, 572), fill=AMBER_BAND, outline=AMBER)
        draw.rectangle((lx + 6, 560, lx + 12, 572), fill=EMERALD_BAND, outline=EMERALD)
        draw_text(draw, (lx + 17, 566), "Hold", 12, SOFT, style="M")

        # Left plot interior, grid, ticks
        x0, y0, x1, y1 = LEFT_PLOT
        draw.rectangle((x0, y0, x1, y1), fill=PLOT_BG, outline=CARD_EDGE, width=1)
        for val in (-4, -2, 0, 2, 4):
            _, py = self._left_xy(0, val)
            draw.line((x0 + 1, py, x1 - 1, py), fill=ZERO_LINE if val == 0 else GRID, width=1)
            lbl = signed(val, 0) if val != 0 else "0"
            draw_text(draw, (x0 - 8, py), lbl, 12, SOFT if val == 0 else MUTED, style="MONO", align="r")
        for sec in range(0, 31, 5):
            px, _ = self._left_xy(sec / DT, 0)
            if 0 < sec < 30:
                draw.line((px, y0 + 1, px, y1 - 1), fill=GRID, width=1)
            draw_text(draw, (px, y1 + 14), f"{sec}s", 12, MUTED, style="MONO", align="m")
        draw_text(draw, ((x0 + x1) / 2.0, 871), "Simulation Time (s)  ·  50 Hz control loop", 12, MUTED, style="R", align="m")

        # --- Right Card Static Chrome ---
        draw_text(draw, (824, 566), "Blind Hold Gate Sensors (Actor 60D Frame)", 16, INK, style="B", fit=500)
        draw_text(draw, (1568, 566), "100% joint-only inputs", 12, EMERALD_BRIGHT, style="M", align="r")
        # Right card legend row (y=591)
        rx = 824.0
        draw.line((rx, 591, rx + 18, 591), fill=CYAN, width=3)
        rx = draw_text(draw, (rx + 23, 591), "‖q̇_meas‖₂ (rad/s)", 12, CYAN, style="M") + 12
        _draw_dashed_hline(draw, rx, rx + 20, 591, CYAN, width=2, dash=6, gap=4)
        rx = draw_text(draw, (rx + 25, 591), f"≤ {self.max_vel:.1f}", 12, CYAN, style="MONO") + 16
        draw.line((rx, 591, rx + 18, 591), fill=VIOLET, width=3)
        rx = draw_text(draw, (rx + 23, 591), "‖τ_norm‖₂", 12, VIOLET, style="M") + 12
        _draw_dashed_hline(draw, rx, rx + 20, 591, VIOLET, width=2, dash=6, gap=4)
        rx = draw_text(draw, (rx + 25, 591), f"≥ {self.min_tau:.2f}", 12, VIOLET, style="MONO") + 16
        draw.rectangle((rx, 585, rx + 11, 597), fill=AMBER_BAND, outline=AMBER)
        rx = draw_text(draw, (rx + 15, 591), "Brake", 11, AMBER, style="M") + 10
        draw.rectangle((rx, 585, rx + 11, 597), fill=EMERALD_BAND, outline=EMERALD)
        draw_text(draw, (rx + 15, 591), "Climb", 11, EMERALD_BRIGHT, style="M")

        # Right plot interior, dual y-axes, ticks, threshold lines
        rx0, ry0, rx1, ry1 = RIGHT_PLOT
        draw.rectangle((rx0, ry0, rx1, ry1), fill=PLOT_BG, outline=CARD_EDGE, width=1)
        for val in (0, 5, 10, 15, 20, 25):
            _, py = self._right_vel_xy(0, val)
            if 0 < val < 25:
                draw.line((rx0 + 1, py, rx1 - 1, py), fill=GRID, width=1)
            draw_text(draw, (rx0 - 8, py), f"{val}", 12, CYAN, style="MONO", align="r")

        for val in (0.0, 0.5, 1.0, 1.5, 2.0):
            _, py = self._right_tau_xy(0, val)
            draw_text(draw, (rx1 + 8, py), f"{val:.1f}", 12, VIOLET, style="MONO", align="l")

        for sec in range(0, 31, 5):
            px, _ = self._right_vel_xy(sec / DT, 0)
            if 0 < sec < 30:
                draw.line((px, ry0 + 1, px, ry1 - 1), fill=GRID, width=1)
            draw_text(draw, (px, ry1 + 13), f"{sec}s", 12, MUTED, style="MONO", align="m")

        # Static dashed thresholds on right plot (visible across full timeline)
        _, y_vel_th = self._right_vel_xy(0, self.max_vel)
        _draw_dashed_hline(draw, rx0 + 1, rx1 - 1, y_vel_th, mix(CYAN, PLOT_BG, 0.35), width=1, dash=7, gap=5)
        _, y_tau_th = self._right_tau_xy(0, self.min_tau)
        _draw_dashed_hline(draw, rx0 + 1, rx1 - 1, y_tau_th, mix(VIOLET, PLOT_BG, 0.35), width=1, dash=7, gap=5)

        return img

    def _render_left_traces(self) -> Image.Image:
        """Pre-render full 30 s antialiased traces inside LEFT_PLOT at 3x supersampling."""
        x0, y0, x1, y1 = LEFT_PLOT
        pw, ph, scale = x1 - x0 - 2, y1 - y0 - 2, 3
        big = Image.new("RGB", (pw * scale, ph * scale), PLOT_BG)
        draw = ImageDraw.Draw(big)

        def to_local(step_1idx: float, wx: float) -> tuple[float, float]:
            u = np.clip(step_1idx / HORIZON, 0.0, 1.0)
            v = np.clip((wx - WX_MIN) / (WX_MAX - WX_MIN), 0.0, 1.0)
            return (u * pw * scale, (1.0 - v) * ph * scale)

        # Shaded Hold-gate bands (amber while streak==0, emerald while streak>=1)
        for k in range(HORIZON):
            bridging = bool(self.trace[k, 5])
            if bridging:
                streak = int(self.trace[k, 4])
                bx0 = (k / HORIZON) * pw * scale
                bx1 = ((k + 1) / HORIZON) * pw * scale
                fill = EMERALD_BAND if streak > 0 else AMBER_BAND
                draw.rectangle((bx0, 0, bx1, ph * scale), fill=fill)

        # Re-draw gridlines softly over bands
        for val in (-4, -2, 0, 2, 4):
            _, py = to_local(0, val)
            draw.line((0, py, pw * scale, py), fill=ZERO_LINE if val == 0 else GRID, width=scale)
        for sec in range(5, 30, 5):
            px, _ = to_local(sec / DT, 0)
            draw.line((px, 0, px, ph * scale), fill=GRID, width=scale)

        # Subtle vertical dashed markers for same-direction speed ramps (0 Hold stop)
        for r_step, _, _ in self.run["ramp_steps"]:
            rx, _ = to_local(r_step, 0)
            _draw_dashed_vline(draw, rx, 0, ph * scale, mix(MINT_RAMP, PLOT_BG, 0.45), width=scale, dash=6 * scale, gap=5 * scale)

        # Stepped commanded omega_x line
        cmd_pts: list[tuple[float, float]] = [to_local(0, self.trace[0, 0])]
        for k in range(HORIZON):
            wx = self.trace[k, 0]
            if k > 0 and wx != self.trace[k - 1, 0]:
                cmd_pts.append(to_local(k, self.trace[k - 1, 0]))
                cmd_pts.append(to_local(k, wx))
            cmd_pts.append(to_local(k + 1, wx))
        draw.line(cmd_pts, fill=CMD_COLOR, width=2 * scale)

        # Pen omega_x (eval only) colored by direction (blue CCW, orange CW)
        prev_pt = to_local(1, self.trace[0, 1])
        for k in range(1, HORIZON):
            pt = to_local(k + 1, self.trace[k, 1])
            col = CCW_LINE if self.trace[k, 1] >= 0.0 else CW_LINE
            draw.line((prev_pt[0], prev_pt[1], pt[0], pt[1]), fill=col, width=round(2.4 * scale))
            prev_pt = pt

        return big.resize((pw, ph), Image.Resampling.LANCZOS)

    def _render_right_traces(self) -> Image.Image:
        """Pre-render full 30 s antialiased blind Hold sensor traces inside RIGHT_PLOT at 3x supersampling."""
        x0, y0, x1, y1 = RIGHT_PLOT
        pw, ph, scale = x1 - x0 - 2, y1 - y0 - 2, 3
        big = Image.new("RGB", (pw * scale, ph * scale), PLOT_BG)
        draw = ImageDraw.Draw(big)

        def to_vel(step_1idx: float, vel: float) -> tuple[float, float]:
            u = np.clip(step_1idx / HORIZON, 0.0, 1.0)
            v = np.clip((vel - VEL_MIN) / (VEL_MAX - VEL_MIN), 0.0, 1.0)
            return (u * pw * scale, (1.0 - v) * ph * scale)

        def to_tau(step_1idx: float, tau: float) -> tuple[float, float]:
            u = np.clip(step_1idx / HORIZON, 0.0, 1.0)
            v = np.clip((tau - TAU_MIN) / (TAU_MAX - TAU_MIN), 0.0, 1.0)
            return (u * pw * scale, (1.0 - v) * ph * scale)

        # Shaded Hold-gate bands (amber while braking, emerald while climbing)
        for k in range(HORIZON):
            if bool(self.trace[k, 5]):
                streak = int(self.trace[k, 4])
                bx0 = (k / HORIZON) * pw * scale
                bx1 = ((k + 1) / HORIZON) * pw * scale
                draw.rectangle((bx0, 0, bx1, ph * scale), fill=EMERALD_BAND if streak > 0 else AMBER_BAND)

        # Gridlines
        for val in (5, 10, 15, 20):
            _, py = to_vel(0, val)
            draw.line((0, py, pw * scale, py), fill=GRID, width=scale)
        for sec in range(5, 30, 5):
            px, _ = to_vel(sec / DT, 0)
            draw.line((px, 0, px, ph * scale), fill=GRID, width=scale)

        # Bright threshold lines inside elapsed area
        _, y_vel_th = to_vel(0, self.max_vel)
        _draw_dashed_hline(draw, 0, pw * scale, y_vel_th, CYAN, width=round(1.6 * scale), dash=8 * scale, gap=5 * scale)
        _, y_tau_th = to_tau(0, self.min_tau)
        _draw_dashed_hline(draw, 0, pw * scale, y_tau_th, VIOLET, width=round(1.6 * scale), dash=8 * scale, gap=5 * scale)

        # Torque norm curve first (secondary), then joint velocity norm curve (primary)
        tau_pts = [to_tau(k + 1, self.trace[k, 3]) for k in range(HORIZON)]
        draw.line(tau_pts, fill=mix(VIOLET, PLOT_BG, 0.12), width=round(1.8 * scale))

        vel_pts = [to_vel(k + 1, self.trace[k, 2]) for k in range(HORIZON)]
        draw.line(vel_pts, fill=CYAN, width=round(2.4 * scale))

        return big.resize((pw, ph), Image.Resampling.LANCZOS)

    def compose_frame(self, frame_idx: int, closeup_rgb: np.ndarray, top_rgb: np.ndarray) -> Image.Image:
        """Compose one 1600x900 RGB frame for rendered index ``frame_idx`` (0..749)."""
        step_1idx = min(STRIDE * (frame_idx + 1), HORIZON)
        row = self.trace[step_1idx - 1]
        cmd_wx, pen_wx, vel_l2, tau_l2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        streak, bridging, bridges_done = int(row[4]), bool(row[5]), int(row[6])
        net_rev, stage_idx, pending_wx, just_released = float(row[7]), int(row[8]), float(row[9]), bool(row[10])

        img = self.base_canvas.copy()
        img.paste(Image.fromarray(closeup_rgb), (CAM_LEFT_X0, CAM_Y0))
        img.paste(Image.fromarray(top_rgb), (CAM_RIGHT_X0, CAM_Y0))

        # Subtle translucent camera corner labels
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        cam_y_bot = CAM_Y0 + CAM_H - 10

        def corner_tag(x0: int, text_val: str, align: str = "l", text_col=INK) -> None:
            _assert_clean_label(text_val)
            tw = text_width(text_val, 12, "M")
            bw, bh = tw + 18, 24
            bx0 = x0 if align == "l" else x0 - bw
            odraw.rounded_rectangle((bx0, cam_y_bot - bh, bx0 + bw, cam_y_bot), radius=6, fill=(13, 17, 23, 198))
            draw_text(odraw, (bx0 + bw / 2, cam_y_bot - bh / 2), text_val, 12, (*text_col, 255), style="M", align="m")

        corner_tag(CAM_LEFT_X0 + 10, "CLOSE-UP VIEW", "l")
        corner_tag(CAM_LEFT_X0 + CAM_W - 10, "Noise: ±2 mrad · ±0.04 rad/s · ±0.5% τ", "r", SOFT)
        corner_tag(CAM_RIGHT_X0 + 10, "TOP VIEW", "l")
        corner_tag(
            CAM_RIGHT_X0 + CAM_W - 10,
            f"Seed {self.run['seed']} · {self.passed_count}/{self.screened_count} noisy seeds passed",
            "r",
            EMERALD_BRIGHT if self.passed_count == self.screened_count else SOFT,
        )
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(img)

        # --- Dynamic Header Status Pill ---
        if bridging:
            if streak == 0:
                pill_text, pill_color = f"HOLD GATE (0/{self.min_hold})", AMBER_PILL
            else:
                pill_text, pill_color = f"HOLD GATE ({streak}/{self.min_hold})", EMERALD_PILL
        elif cmd_wx > SPINNING_EPS:
            pill_text, pill_color = "SPIN CCW", CCW_PILL
        elif cmd_wx < -SPINNING_EPS:
            pill_text, pill_color = "SPIN CW", CW_PILL
        else:
            pill_text, pill_color = "HOLD", AMBER_PILL
        draw_pill(draw, (1356, 8, 1582, 38), pill_text, fill=pill_color, size=15, style="B")

        # --- Header Row 2 Stats ---
        sy = ROW1_H + (HEADER_H - ROW1_H) / 2.0

        def stat(x: float, label: str, val: str, val_col=INK) -> float:
            x_end = draw_text(draw, (x, sy), label, 13, MUTED, style="M")
            return draw_text(draw, (x_end + 7, sy), val, 15, val_col, style="MONOB")

        stat(18, "Sim t:", f"{step_1idx * DT:05.2f} / 30.00 s", INK)
        if bridging:
            cmd_str = f"0.0 → {signed(pending_wx, 1)} rad/s"
            cmd_col = EMERALD_BRIGHT if streak > 0 else AMBER
        else:
            cmd_str = f"{signed(cmd_wx, 1)} rad/s"
            cmd_col = CCW_LINE if cmd_wx > 0 else CW_LINE
        stat(234, "Cmd ωx:", cmd_str, cmd_col)
        pen_col = CCW_LINE if pen_wx >= 0 else CW_LINE
        stat(476, "Pen ωx (eval only):", f"{signed(pen_wx, 2)} rad/s", pen_col)
        stat(758, "Net Rev:", f"{signed(net_rev, 2)} rev", EMERALD_BRIGHT)
        stat(956, "Hold Reversals:", f"{bridges_done} / 4", INK)

        # Stage indicator (right-aligned)
        stage_spec = STAGES[stage_idx]
        if bridging:
            stage_msg = f"Stage {stage_spec.index}/7 · Blind Hold Gate → {'CCW' if pending_wx > 0 else 'CW'} {signed(pending_wx, 1)}"
            stage_col = EMERALD_BRIGHT if streak > 0 else AMBER
        else:
            stage_msg = f"Stage {stage_spec.index}/7 · {stage_spec.active_label}"
            stage_col = MINT_RAMP if stage_spec.kind == "ramp" else SOFT
        draw_text(draw, (1582, sy), stage_msg, 13, stage_col, style="B", align="r", fit=440)

        # --- Left Plot Dynamic Traces & Playhead ---
        lx0, ly0, lx1, ly1 = LEFT_PLOT
        lpw = lx1 - lx0 - 2
        l_split = max(1, min(lpw, round(lpw * step_1idx / HORIZON)))
        img.paste(self.left_trace_img.crop((0, 0, l_split, self.left_trace_img.height)), (lx0 + 1, ly0 + 1))

        # Annotate Hold bands & Stop-free Ramps once reached
        for hw in self.run["hold_windows"]:
            if step_1idx >= hw["start"] + 1:
                hx0, _ = self._left_xy(hw["start"], 0)
                end_s = hw["release"] if (hw["release"] is not None and step_1idx >= hw["release"]) else step_1idx
                hx1, _ = self._left_xy(end_s, 0)
                draw_text(draw, ((hx0 + hx1) / 2.0, ly0 + 11), f"H{hw['id']}", 11, AMBER, style="MONOB", align="m")
        for r_step, _, _ in self.run["ramp_steps"]:
            if step_1idx >= r_step + 1:
                rx, _ = self._left_xy(r_step, 0)
                draw_text(draw, (rx + 4, ly0 + 11), "0 Hold", 10, MINT_RAMP, style="B", align="l")

        lpx, lpy_cmd = self._left_xy(step_1idx, cmd_wx)
        _, lpy_pen = self._left_xy(step_1idx, pen_wx)
        draw.line((lpx, ly0 + 1, lpx, ly1 - 1), fill=(220, 228, 240), width=1)
        draw.ellipse((lpx - 4, lpy_cmd - 4, lpx + 4, lpy_cmd + 4), fill=CMD_COLOR, outline=PLOT_BG)
        draw.ellipse((lpx - 5, lpy_pen - 5, lpx + 5, lpy_pen + 5), fill=pen_col, outline=INK)

        # --- Right Plot Dynamic Traces & Playhead ---
        rx0, ry0, rx1, ry1 = RIGHT_PLOT
        rpw = rx1 - rx0 - 2
        r_split = max(1, min(rpw, round(rpw * step_1idx / HORIZON)))
        img.paste(self.right_trace_img.crop((0, 0, r_split, self.right_trace_img.height)), (rx0 + 1, ry0 + 1))

        # Threshold inline tags on right plot (right-aligned: 4.5 above cyan line, 0.20 below violet line)
        _, y_vel_th = self._right_vel_xy(0, self.max_vel)
        draw.rounded_rectangle((rx1 - 82, y_vel_th - 16, rx1 - 4, y_vel_th - 2), radius=3, fill=(14, 24, 36))
        draw_text(draw, (rx1 - 8, y_vel_th - 9), f"≤ {self.max_vel:.1f} rad/s", 10, CYAN, style="MONOB", align="r")

        _, y_tau_th = self._right_tau_xy(0, self.min_tau)
        draw.rounded_rectangle((rx1 - 54, y_tau_th + 2, rx1 - 4, y_tau_th + 15), radius=3, fill=(28, 18, 42))
        draw_text(draw, (rx1 - 8, y_tau_th + 9), f"≥ {self.min_tau:.2f}", 10, VIOLET, style="MONOB", align="r")

        # Hold window labels on right plot
        for hw in self.run["hold_windows"]:
            if step_1idx >= hw["start"] + 1:
                hx0, _ = self._right_vel_xy(hw["start"], 0)
                end_s = hw["release"] if (hw["release"] is not None and step_1idx >= hw["release"]) else step_1idx
                hx1, _ = self._right_vel_xy(end_s, 0)
                draw_text(draw, ((hx0 + hx1) / 2.0, ry0 + 11), f"H{hw['id']}", 11, AMBER, style="MONOB", align="m")

        rpx, rpy_vel = self._right_vel_xy(step_1idx, vel_l2)
        _, rpy_tau = self._right_tau_xy(step_1idx, tau_l2)
        draw.line((rpx, ry0 + 1, rpx, ry1 - 1), fill=(220, 228, 240), width=1)
        draw.ellipse((rpx - 4, rpy_tau - 4, rpx + 4, rpy_tau + 4), fill=VIOLET, outline=INK)
        draw.ellipse((rpx - 5, rpy_vel - 5, rpx + 5, rpy_vel + 5), fill=CYAN, outline=INK)

        # --- Live Sensor Check Badges & 15-Cell Blind Hold Streak Bar (y = 824..880) ---
        vel_ok = vel_l2 <= self.max_vel
        tau_ok = (tau_l2 >= self.min_tau) or (vel_l2 <= self.static_vel)

        draw_text(draw, (824, 835), "Blind Hold Streak:", 13, INK, style="B")

        vel_badge = f"‖q̇_meas‖₂ {vel_l2:5.2f} {'≤' if vel_ok else '>'} {self.max_vel:.1f} {'✓' if vel_ok else '✕'}"
        draw_pill(
            draw,
            (964, 824, 1170, 846),
            vel_badge,
            fill=(15, 56, 44) if vel_ok else (56, 36, 18),
            text_color=EMERALD_BRIGHT if vel_ok else AMBER,
            size=11,
            style="MONOB",
            outline=EMERALD if vel_ok else AMBER,
            radius=5,
        )

        tau_badge = f"‖τ_norm‖₂ {tau_l2:4.2f} {'≥' if tau_ok else '<'} {self.min_tau:.2f} {'✓' if tau_ok else '✕'}"
        draw_pill(
            draw,
            (1180, 824, 1384, 846),
            tau_badge,
            fill=(15, 56, 44) if tau_ok else (56, 36, 18),
            text_color=EMERALD_BRIGHT if tau_ok else AMBER,
            size=11,
            style="MONOB",
            outline=EMERALD if tau_ok else AMBER,
            radius=5,
        )

        if bridging:
            if just_released or streak >= self.min_hold:
                streak_lbl, streak_col = f"{self.min_hold}/{self.min_hold} RELEASED", EMERALD_BRIGHT
            elif streak > 0:
                streak_lbl, streak_col = f"{streak:2d}/{self.min_hold} CLIMBING", EMERALD_BRIGHT
            else:
                streak_lbl, streak_col = f" 0/{self.min_hold} BRAKING", AMBER
        else:
            streak_lbl, streak_col = f" 0/{self.min_hold} STANDBY", MUTED
        draw_text(draw, (1568, 835), streak_lbl, 13, streak_col, style="MONOB", align="r", fit=178)

        # 15-cell streak bar
        bar_x0, bar_x1, bar_y0, bar_y1 = 824, 1568, 853, 877
        gap = 4
        cell_w = (bar_x1 - bar_x0 - gap * (self.min_hold - 1)) / self.min_hold
        for idx in range(self.min_hold):
            cx0 = bar_x0 + idx * (cell_w + gap)
            cx1 = cx0 + cell_w
            lit = bridging and (idx < streak)
            if lit:
                is_head = idx == streak - 1
                c_fill = EMERALD_BRIGHT if is_head else EMERALD
                c_out = (167, 243, 208) if is_head else EMERALD_BRIGHT
                c_txt = (10, 22, 18)
            elif bridging and streak == 0:
                c_fill = (42, 32, 19)
                c_out = AMBER
                c_txt = AMBER
            else:
                c_fill = TRACK
                c_out = CARD_EDGE
                c_txt = (92, 104, 124)
            draw.rounded_rectangle((cx0, bar_y0, cx1, bar_y1), radius=4, fill=c_fill, outline=c_out, width=1)
            draw_text(draw, ((cx0 + cx1) / 2.0, (bar_y0 + bar_y1) / 2.0), str(idx + 1), 11, c_txt, style="MONOB", align="m")

        return img


# --- Parallel Chunk Rendering & Video Assembly ----------------------------------------------------
def _render_chunk_worker(job: tuple[Path, Path, int, int, tuple[int, int]]) -> int:
    """Render frames ``[start_idx, end_idx)`` via MuJoCo Mesa EGL + composite HUD into a video part."""
    data_path, part_path, start_idx, end_idx, screen_summary = job
    blob = np.load(data_path, allow_pickle=True)
    run = blob["meta"].item()
    run["trace"] = blob["trace"]
    qpos_all = blob["qpos"]

    composer = FrameComposer(run, screen_summary)
    env = make_env(render=True)
    env.reset(seed=run["seed"])
    model, data = env.model, env.data
    renderer = mujoco.Renderer(model, CAM_H, CAM_W)

    count = 0
    with imageio.get_writer(
        str(part_path),
        fps=FPS,
        codec="libx264",
        pixelformat="yuv420p",
        quality=None,
        macro_block_size=None,
        output_params=[
            "-crf", "18",
            "-preset", "medium",
            "-threads", "2",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
        ],
    ) as writer:
        for fidx in range(start_idx, end_idx):
            data.qpos[:] = qpos_all[fidx]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera="closeup")
            closeup = renderer.render().copy()
            renderer.update_scene(data, camera="top")
            top = renderer.render().copy()
            composed = composer.compose_frame(fidx, closeup, top)
            writer.append_data(np.asarray(composed))
            count += 1

    renderer.close()
    env.close()
    return count


def render_stills(run: dict[str, Any], screen_summary: tuple[int, int], out_dir: Path) -> list[Path]:
    """Render 8 representative PNG frames spanning all key regimes for visual inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    composer = FrameComposer(run, screen_summary)
    env = make_env(render=True)
    env.reset(seed=run["seed"])
    model, data = env.model, env.data
    renderer = mujoco.Renderer(model, CAM_H, CAM_W)
    qpos_all = run["qpos"]
    trace = run["trace"]

    hws = run["hold_windows"]
    # Pick informative rendered frame indices (0..749, where step_1idx = 2*(fidx+1))
    def fidx_for_step(step_1idx: int) -> int:
        return max(0, min(TOTAL_FRAMES - 1, (step_1idx // STRIDE) - 1))

    # Find a braking frame (streak==0) and a climbing frame (streak in 6..13) inside Hold 1,
    # and a climbing/release frame inside Hold 2.
    h1_brake = next((k + 1 for k in range(hws[0]["start"], hws[0]["release"]) if (k + 1) % STRIDE == 0 and trace[k, 4] == 0), hws[0]["start"] + 2)
    h1_climb = next((k + 1 for k in range(hws[0]["start"], hws[0]["release"]) if (k + 1) % STRIDE == 0 and 7 <= trace[k, 4] <= 13), hws[0]["release"] - 4)
    h2_climb = next((k + 1 for k in range(hws[1]["start"], hws[1]["release"]) if (k + 1) % STRIDE == 0 and 9 <= trace[k, 4] <= 15), hws[1]["release"] - 2)

    targets = [
        ("01_start_ccw_1p6", fidx_for_step(100)),
        ("02_ramp_ccw_3p5", fidx_for_step(250)),
        ("03_hold1_braking", fidx_for_step(h1_brake)),
        ("04_hold1_streak_climbing", fidx_for_step(h1_climb)),
        ("05_ramp_cw_4p0", fidx_for_step(620)),
        ("06_hold2_reversal", fidx_for_step(h2_climb)),
        ("07_cw_1p6", fidx_for_step(1030)),
        ("08_final_frame", TOTAL_FRAMES - 1),
    ]

    saved: list[Path] = []
    for name, fidx in targets:
        data.qpos[:] = qpos_all[fidx]
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="closeup")
        closeup = renderer.render().copy()
        renderer.update_scene(data, camera="top")
        top = renderer.render().copy()
        composed = composer.compose_frame(fidx, closeup, top)
        p = out_dir / f"{name}_f{fidx:03d}.png"
        composed.save(p)
        saved.append(p)
        print(f"Saved still: {p} (step={(fidx + 1) * STRIDE})", flush=True)

    renderer.close()
    env.close()
    return saved


def render_video(run: dict[str, Any], screen_summary: tuple[int, int], output_path: Path, workers: int) -> dict[str, Any]:
    import imageio_ffmpeg

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="allex_blind_hold_") as tmp:
        scratch = Path(tmp)
        data_path = scratch / "rollout.npz"
        meta = {k: v for k, v in run.items() if k not in ("trace", "qpos")}
        np.savez(data_path, meta=np.array(meta, dtype=object), trace=run["trace"], qpos=run["qpos"])

        n_workers = max(1, min(workers, TOTAL_FRAMES))
        cuts = [round(TOTAL_FRAMES * k / n_workers) for k in range(n_workers + 1)]
        parts = [scratch / f"part_{k:02d}.mp4" for k in range(n_workers)]
        jobs = [(data_path, part, a, b, screen_summary) for part, a, b in zip(parts, cuts[:-1], cuts[1:], strict=True) if b > a]

        t0 = time.perf_counter()
        with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as pool:
            counts = list(pool.map(_render_chunk_worker, jobs))
        render_s = time.perf_counter() - t0
        if sum(counts) != TOTAL_FRAMES:
            raise RuntimeError(f"Rendered {sum(counts)} frames, expected {TOTAL_FRAMES}")

        listing = scratch / "parts.txt"
        listing.write_text("".join(f"file '{part.resolve()}'\n" for _, part, *_ in jobs), encoding="utf-8")
        joined = scratch / output_path.name
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(joined)],
            check=True,
        )

        # Strict full-frame decode check before publishing.
        subprocess.run([ffmpeg, "-v", "error", "-i", str(joined), "-f", "null", "-"], check=True)
        decoded = 0
        with imageio.get_reader(str(joined)) as stream:
            meta_vid = stream.get_meta_data()
            for frame in stream:
                if frame.shape != (H, W, 3):
                    raise RuntimeError(f"Frame {decoded} has unexpected shape {frame.shape}")
                decoded += 1
        if decoded != TOTAL_FRAMES:
            raise RuntimeError(f"Decoded {decoded} frames, expected {TOTAL_FRAMES}")

        shutil.copyfile(joined, output_path)
        size_bytes = output_path.stat().st_size
        return {
            "path": str(output_path),
            "frames": decoded,
            "fps": FPS,
            "duration_s": decoded / FPS,
            "resolution": f"{W}x{H}",
            "size_bytes": size_bytes,
            "size_mb": size_bytes / 1e6,
            "render_wall_s": render_s,
            "meta": {k: str(v) for k, v in meta_vid.items()},
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=10, help="Parallel CPU Mesa EGL worker processes")
    parser.add_argument("--seed", type=int, default=None, help="Force a specific seed (default: lowest passing seed, preferring 0)")
    parser.add_argument("--stills", type=Path, default=None, help="Render 8 representative PNG stills here (skips MP4 if --stills-only)")
    parser.add_argument("--stills-only", action="store_true", help="Only render PNG stills (fast visual layout check)")
    parser.add_argument("--metrics-json", type=Path, default=None, help="Optional JSON path for screening + per-segment metrics")
    args = parser.parse_args()

    print(f"Screening {len(SCREEN_SEEDS)} noisy seeds ({SCREEN_SEEDS[0]}..{SCREEN_SEEDS[-1]}) on {ENV_ID}...", flush=True)
    t0 = time.perf_counter()
    screened = screen_seeds(args.checkpoint, workers=args.workers)
    passed = [r for r in screened if r["passed"]]
    print(f"Screening complete in {time.perf_counter() - t0:.1f}s — Honest noisy pass rate: {len(passed)}/{len(screened)}", flush=True)
    for r in screened:
        waits = [s["hold_wait_steps"] for s in r["segments"] if s["kind"] == "reversal"]
        print(
            f"  seed {r['seed']}: {'PASS' if r['passed'] else 'FAIL'} | steps={r['steps']:4d} ({r['end']:8s}) "
            f"| reversals={r['bridges_completed']}/4 | ramp_stops={r['ramp_hold_stops']} "
            f"| net={r['net_rev']:+6.2f} rev | hold_waits={waits}",
            flush=True,
        )

    if args.seed is not None:
        chosen_seed = args.seed
    else:
        if not passed:
            raise RuntimeError("No noisy seed passed the 30 s sequence!")
        chosen_seed = passed[0]["seed"]  # Prefers seed 0 if it passes, else lowest passing seed.

    print(f"\nRecording full 50 Hz telemetry + kinematics for seed {chosen_seed}...", flush=True)
    run = run_sequence(chosen_seed, args.checkpoint, record_trace=True)
    if not run["passed"]:
        raise RuntimeError(f"Chosen seed {chosen_seed} failed during trace recording: {run['end']}")

    print(f"\nPer-segment metrics (seed {chosen_seed}):", flush=True)
    for seg in run["segments"]:
        if seg["kind"] == "reversal":
            print(
                f"  Stage {seg['stage']} ({seg['label']}): "
                f"Hold wait={seg['hold_wait_steps']} steps ({seg['hold_wait_s']:.2f}s; brake={seg['braking_steps']}, climb={seg['climbing_steps']}), "
                f"release ||ω_ema||={seg['pen_omega_ema_norm_at_release']:.2f} rad/s (||ω_perp||={seg['pen_omega_perp_norm_at_release']:.2f} rad/s), "
                f"spin={seg['spin_steps']} steps, mean ωx={seg['mean_wx_inst_rad_s']:+.2f} rad/s, net={seg['net_rev_along_cmd']:+.2f} rev",
                flush=True,
            )
        else:
            print(
                f"  Stage {seg['stage']} ({seg['label']}): "
                f"Hold wait=0 steps, spin={seg['spin_steps']} steps, "
                f"mean ωx={seg['mean_wx_inst_rad_s']:+.2f} rad/s, net={seg['net_rev_along_cmd']:+.2f} rev",
                flush=True,
            )

    screen_summary = (len(passed), len(screened))
    if args.stills is not None:
        render_stills(run, screen_summary, args.stills)

    video_info: dict[str, Any] | None = None
    if not args.stills_only:
        print(f"\nRendering {TOTAL_FRAMES} HD frames ({W}x{H} @ {FPS} fps) across {args.workers} CPU Mesa EGL workers...", flush=True)
        video_info = render_video(run, screen_summary, args.output, workers=args.workers)
        print(
            f"Video verified: {video_info['path']} | {video_info['resolution']} | "
            f"{video_info['frames']} frames ({video_info['duration_s']:.2f}s @ {FPS}fps) | "
            f"{video_info['size_mb']:.2f} MB | rendered in {video_info['render_wall_s']:.1f}s",
            flush=True,
        )

    if args.metrics_json is not None:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(args.checkpoint),
            "env_id": ENV_ID,
            "noisy_pass_rate": f"{len(passed)}/{len(screened)}",
            "passed_count": len(passed),
            "screened_count": len(screened),
            "chosen_seed": chosen_seed,
            "screened_seeds": [
                {
                    "seed": r["seed"],
                    "passed": r["passed"],
                    "steps": r["steps"],
                    "end": r["end"],
                    "bridges_completed": r["bridges_completed"],
                    "ramp_hold_stops": r["ramp_hold_stops"],
                    "net_rev": r["net_rev"],
                    "hold_waits": [s["hold_wait_steps"] for s in r["segments"] if s["kind"] == "reversal"],
                }
                for r in screened
            ],
            "chosen_run": {k: v for k, v in run.items() if k not in ("trace", "qpos")},
            "video": video_info,
        }
        args.metrics_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved metrics JSON: {args.metrics_json}", flush=True)


if __name__ == "__main__":
    main()
