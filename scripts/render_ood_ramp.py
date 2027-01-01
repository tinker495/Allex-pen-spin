#!/usr/bin/env python3
"""Render a continuous linear velocity-ramp evaluation video for a Blind policy.

    JAX_PLATFORMS=cpu MUJOCO_GL=egl python scripts/render_ood_ramp.py \\
        --checkpoint runs/blind_rlpd/best --min-omega -6.0 --max-omega 6.0 --duration 30

Sweeps the commanded palm-normal angular velocity ``omega_cmd_x`` linearly across
``[min_omega, max_omega]`` over ``duration`` seconds, highlighting the in-distribution
training envelope versus out-of-distribution (OOD) extrapolation zones.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import render_3way_comparison as base  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from allex_pen_spin.core import allex_hand as hand  # noqa: E402

blind = base.blind
DT = 0.02
STRIDE = 2  # 50 Hz control -> 25 fps video
FPS = 25
TRAIN_MAX = float(blind.PALM_CRADLE_HUB_CMD.max_cmd_speed_rad_s)

NO_SPIN_STUCK = replace(
    blind.PALM_CRADLE_HUB_CMD,
    cradle_bridge=replace(blind.PALM_CRADLE_HUB_CMD.cradle_bridge, max_spin_stall_steps=10**9),
)


def ramp_wx(step: int, total_steps: int, w_min: float, w_max: float) -> float:
    return w_min + (w_max - w_min) * (step / float(max(1, total_steps - 1)))


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def run_ramp(
    policy,
    *,
    steps: int,
    w_min: float,
    w_max: float,
    render_size: tuple[int, int] | None = None,
    noise_seed: int | None = None,
) -> dict:
    noise = {} if noise_seed is None else {"obs_noise": True, "pos_jitter_m": 0.001, "yaw_jitter_rad": 0.02}
    first = (ramp_wx(0, steps, w_min, w_max), 0.0, 0.0)
    ropts = base.render_options(render_size) if render_size is not None else {}
    env = base.blind_eval.make_env(
        base.blind_eval.PLAY_ENV,
        horizon=steps + 1,
        fixed_omega_cmd=first,
        cmd_spec=NO_SPIN_STUCK,
        **noise,
        **ropts,
    )
    env.show_spin_axis = True
    obs, _ = env.reset(seed=noise_seed or 0)
    prev_axis = env.get_state().pen_axis_palm[0].copy()

    t_arr, cmd_arr, wx_raw_arr, wx_ema_arr, angle_arr, torq_arr = [], [], [], [], [], []
    close_frames, top_frames = [], []
    wx_ema = 0.0
    cum_rad = 0.0
    term_reason = "completed"
    term_step = steps
    effort_limit = np.asarray(hand.EFFORT_LIMIT, dtype=np.float64)

    def grab_pair():
        env.camera = "closeup"
        c_img = env.render()
        env.camera = "top"
        t_img = env.render()
        return c_img, t_img

    for step in range(steps):
        wx_cmd = ramp_wx(step, steps, w_min, w_max)
        env.fixed_omega_cmd = (wx_cmd, 0.0, 0.0)
        env.request_omega_cmd((wx_cmd, 0.0, 0.0), via_cradle=False)
        obs = env._observe()

        if render_size is not None and (step % STRIDE == 0):
            c_img, t_img = grab_pair()
            close_frames.append(c_img)
            top_frames.append(t_img)

        obs, _, terminated, truncated, info = env.step(policy(obs))
        st = env.get_state()
        axis = st.pen_axis_palm[0].copy()
        a0 = prev_axis.copy()
        a1 = axis.copy()
        if float(np.dot(a0, a1)) < 0.0:
            a1 = -a1
        cross_x = float(np.cross(a0, a1)[0])
        dot_01 = float(np.clip(np.dot(a0, a1), -1.0, 1.0))
        dtheta = float(np.arctan2(cross_x, dot_01))
        wx_inst = dtheta / DT
        wx_ema = 0.85 * wx_ema + 0.15 * wx_inst
        cum_rad += dtheta
        prev_axis = axis

        tau_norm = np.abs(np.asarray(st.actuator_torque[0], dtype=np.float64)) / effort_limit
        torq_pct = float(np.mean(tau_norm) * 100.0)

        t_arr.append((step + 1) * DT)
        cmd_arr.append(wx_cmd)
        wx_raw_arr.append(wx_inst)
        wx_ema_arr.append(wx_ema)
        angle_arr.append(cum_rad / (2.0 * np.pi))
        torq_arr.append(torq_pct)

        if terminated:
            term_step = step + 1
            term_reason = "dropped"
            for key in ("dropped", "far_from_palm", "unstable", "pen_dropped"):
                if isinstance(info, dict) and info.get(key):
                    term_reason = key
                    break
            break
        if truncated:
            term_step = step + 1
            term_reason = "truncated"
            break

    env.close()
    return {
        "steps": term_step,
        "reason": term_reason,
        "t": np.asarray(t_arr),
        "cmd": np.asarray(cmd_arr),
        "wx_raw": np.asarray(wx_raw_arr),
        "wx_ema": np.asarray(wx_ema_arr),
        "rev": np.asarray(angle_arr),
        "torq": np.asarray(torq_arr),
        "close_frames": close_frames,
        "top_frames": top_frames,
    }


def make_chart_background(res: dict, *, steps: int, w_min: float, w_max: float, width: int, height: int) -> tuple[np.ndarray, dict]:
    duration = steps * DT
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="#11141a")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.32, left=0.11, right=0.96, top=0.90, bottom=0.10)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    for ax in (ax1, ax2):
        ax.set_facecolor("#181c24")
        ax.tick_params(colors="#d0d7e2", labelsize=10)
        for sp in ax.spines.values():
            sp.set_color("#3a4252")
        ax.grid(True, color="#2b3240", alpha=0.8, linewidth=0.7)

    t = res["t"]
    ylim = max(abs(w_min), abs(w_max), TRAIN_MAX) + 0.5
    t_ood_lo = duration * (-TRAIN_MAX - w_min) / (w_max - w_min) if w_min < -TRAIN_MAX < w_max else None
    t_zero = duration * (0.0 - w_min) / (w_max - w_min) if w_min < 0.0 < w_max else None
    t_ood_hi = duration * (TRAIN_MAX - w_min) / (w_max - w_min) if w_min < TRAIN_MAX < w_max else None

    ax1.axhspan(-ylim, -TRAIN_MAX, color="#c0392b", alpha=0.16, label=f"OOD zone (|ω| > {TRAIN_MAX:.1f} rad/s)")
    ax1.axhspan(TRAIN_MAX, ylim, color="#c0392b", alpha=0.16)
    ax1.axhspan(-TRAIN_MAX, TRAIN_MAX, color="#27ae60", alpha=0.07, label=f"Trained band ([-{TRAIN_MAX:.1f}, +{TRAIN_MAX:.1f}])")
    ax1.axhline(0.0, color="#6c7a91", linewidth=0.9, linestyle=":")
    ax1.axhline(-TRAIN_MAX, color="#e74c3c", linewidth=0.9, linestyle="--", alpha=0.7)
    ax1.axhline(TRAIN_MAX, color="#e74c3c", linewidth=0.9, linestyle="--", alpha=0.7)
    for ax in (ax1, ax2):
        if t_ood_lo is not None:
            ax.axvline(t_ood_lo, color="#e74c3c", linewidth=0.8, linestyle=":", alpha=0.5)
        if t_zero is not None:
            ax.axvline(t_zero, color="#f1c40f", linewidth=0.9, linestyle=":", alpha=0.6)
        if t_ood_hi is not None:
            ax.axvline(t_ood_hi, color="#e74c3c", linewidth=0.8, linestyle=":", alpha=0.5)

    t_full = np.linspace(0.0, duration, steps)
    cmd_full = np.linspace(w_min, w_max, steps)
    ax1.plot(t_full, cmd_full, color="#4fc3f7", linewidth=2.2, linestyle="--", alpha=0.9, label=f"Command ω_x ({w_min:+.1f} → {w_max:+.1f})")
    ax1.plot(t, res["wx_ema"], color="#2ecc71", linewidth=1.2, alpha=0.25)
    ax1.set_xlim(0.0, duration)
    ax1.set_ylim(-ylim, ylim)
    ax1.set_ylabel("Angular Velocity ω_x (rad/s)", color="#e6edf7", fontsize=11, fontweight="bold")
    ax1.set_title("Commanded vs. Measured Pen Spin (Blind RLPD — Zero Vision / Zero Tactile)", color="#ffffff", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=9, facecolor="#11141a", edgecolor="#3a4252", labelcolor="#e6edf7")

    ax2.axhline(0.0, color="#6c7a91", linewidth=0.8, linestyle=":")
    rev_ideal = (w_min * t_full + 0.5 * (w_max - w_min) / duration * t_full * t_full) / (2.0 * np.pi)
    ax2.plot(t_full, rev_ideal, color="#9aa7bd", linewidth=1.5, linestyle="--", alpha=0.75, label="Ideal integral ∫ω_cmd dt / 2π")
    ax2.plot(t, res["rev"], color="#f39c12", linewidth=1.4, alpha=0.28, label="Cumulative Signed Rev")
    ymin2 = min(-1.0, float(np.min(res["rev"])), float(np.min(rev_ideal))) - 0.8
    ymax2 = max(1.0, float(np.max(res["rev"])), float(np.max(rev_ideal))) + 0.8
    ax2.set_ylim(ymin2, ymax2)
    ax2.set_xlabel(f"Time (s)  [OOD < -{TRAIN_MAX:.1f} | Trained -{TRAIN_MAX:.1f}..+{TRAIN_MAX:.1f} | OOD > +{TRAIN_MAX:.1f}]", color="#e6edf7", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Cumulative Pen Rev", color="#f39c12", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=9, facecolor="#11141a", edgecolor="#3a4252", labelcolor="#e6edf7")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()

    def to_px(ax, x_arr, y_arr):
        pts = ax.transData.transform(np.column_stack([x_arr, y_arr]))
        pts[:, 1] = height - pts[:, 1]
        return pts

    bbox1 = ax1.get_window_extent()
    bbox2 = ax2.get_window_extent()
    meta = {
        "ax1_pts": to_px(ax1, t, res["wx_ema"]),
        "ax1_cmd_pts": to_px(ax1, t, res["cmd"]),
        "ax2_pts": to_px(ax2, t, res["rev"]),
        "ax1_ytop": float(height - bbox1.y1),
        "ax1_ybot": float(height - bbox1.y0),
        "ax2_ytop": float(height - bbox2.y1),
        "ax2_ybot": float(height - bbox2.y0),
    }
    plt.close(fig)
    return buf, meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/blind_rlpd/best", help="Blind policy checkpoint directory")
    parser.add_argument("--min-omega", type=float, default=-6.0, help="Start commanded omega_x (rad/s)")
    parser.add_argument("--max-omega", type=float, default=6.0, help="End commanded omega_x (rad/s)")
    parser.add_argument("--duration", type=float, default=30.0, help="Ramp duration in seconds")
    parser.add_argument("--noise-seeds", type=int, default=5, help="Number of noisy seeds to evaluate")
    parser.add_argument("--output", default="docs/videos/allex_blind_rlpd_ood_ramp_m6_to_p6_30s.mp4", help="Output MP4 path")
    parser.add_argument("--trace-png", default="", help="Optional path to save multi-seed trace plot PNG")
    parser.add_argument("--filmstrip-png", default="", help="Optional path to save 6-frame contact sheet PNG")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    steps = int(round(args.duration / DT))
    w_min, w_max = float(args.min_omega), float(args.max_omega)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path

    print(f"Loading policy: {args.checkpoint}")
    policy = base.load_flashsac_policy(ckpt_path)

    print(f"Running {args.duration:.1f} s linear ramp ({w_min:+.1f} -> {w_max:+.1f} rad/s) with sensor noise (seed=0)...")
    featured = run_ramp(policy, steps=steps, w_min=w_min, w_max=w_max, render_size=(640, 340), noise_seed=0)
    print(
        f"FEATURED (noisy seed=0): {featured['steps']}/{steps} steps ({featured['steps']*DT:.2f}s) reason={featured['reason']} "
        f"min_wx={featured['wx_ema'].min():+.2f} max_wx={featured['wx_ema'].max():+.2f} "
        f"min_rev={featured['rev'].min():+.2f} final_rev={featured['rev'][-1]:+.2f} "
        f"mean_torq={featured['torq'].mean():.1f}% path_rev={np.sum(np.abs(np.diff(featured['rev'], prepend=0.0))):.2f}"
    )

    clean = run_ramp(policy, steps=steps, w_min=w_min, w_max=w_max, render_size=None, noise_seed=None)
    print(
        f"CLEAN (noise-free): {clean['steps']}/{steps} steps ({clean['steps']*DT:.2f}s) reason={clean['reason']} "
        f"min_wx={clean['wx_ema'].min():+.2f} max_wx={clean['wx_ema'].max():+.2f} final_rev={clean['rev'][-1]:+.2f}"
    )

    noisy_runs = [featured]
    for seed in range(1, max(1, args.noise_seeds)):
        nr = run_ramp(policy, steps=steps, w_min=w_min, w_max=w_max, render_size=None, noise_seed=seed)
        noisy_runs.append(nr)
        print(
            f"NOISY seed={seed}: {nr['steps']}/{steps} steps ({nr['steps']*DT:.2f}s) reason={nr['reason']} "
            f"min_wx={nr['wx_ema'].min():+.2f} max_wx={nr['wx_ema'].max():+.2f} "
            f"min_rev={nr['rev'].min():+.2f} final_rev={nr['rev'][-1]:+.2f} mean_torq={nr['torq'].mean():.1f}%"
        )

    if args.trace_png:
        trace_path = Path(args.trace_png)
        if not trace_path.is_absolute():
            trace_path = ROOT / trace_path
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        duration = steps * DT
        t_full = np.linspace(0.0, duration, steps)
        ylim = max(abs(w_min), abs(w_max), TRAIN_MAX) + 0.5
        t_ood_lo = duration * (-TRAIN_MAX - w_min) / (w_max - w_min) if w_min < -TRAIN_MAX < w_max else None
        t_zero = duration * (0.0 - w_min) / (w_max - w_min) if w_min < 0.0 < w_max else None
        t_ood_hi = duration * (TRAIN_MAX - w_min) / (w_max - w_min) if w_min < TRAIN_MAX < w_max else None

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), dpi=150, sharex=True)
        ax1.axhspan(-ylim, -TRAIN_MAX, color="#e74c3c", alpha=0.14, label=f"OOD zone (|ω| > {TRAIN_MAX:.1f} rad/s)")
        ax1.axhspan(TRAIN_MAX, ylim, color="#e74c3c", alpha=0.14)
        ax1.axhspan(-TRAIN_MAX, TRAIN_MAX, color="#2ecc71", alpha=0.08, label=f"Trained band ([-{TRAIN_MAX:.1f}, +{TRAIN_MAX:.1f}])")
        ax1.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        ax2.axhline(0.0, color="gray", linestyle=":", linewidth=0.9)
        for ax in (ax1, ax2):
            if t_ood_lo is not None:
                ax.axvline(t_ood_lo, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.6)
            if t_zero is not None:
                ax.axvline(t_zero, color="#d4ac0d", linestyle="--", linewidth=1.0, alpha=0.8)
            if t_ood_hi is not None:
                ax.axvline(t_ood_hi, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.6)
        ax1.plot(t_full, np.linspace(w_min, w_max, steps), "k--", linewidth=2.2, label=f"Command ω_x ({w_min:+.1f} → {w_max:+.1f} rad/s)")
        for i, nr in enumerate(noisy_runs):
            col = "#27ae60" if i == 0 else "#3498db"
            alpha = 0.90 if i == 0 else 0.42
            lw = 2.0 if i == 0 else 1.2
            lbl1 = f"Video run (noisy seed=0, {nr['steps']*DT:.1f} s)" if i == 0 else (f"Other noisy seeds (1–{len(noisy_runs)-1})" if i == 1 else None)
            lbl2 = "Video run (noisy seed=0)" if i == 0 else (f"Other noisy seeds (1–{len(noisy_runs)-1})" if i == 1 else None)
            ax1.plot(nr["t"], nr["wx_ema"], color=col, alpha=alpha, linewidth=lw, label=lbl1)
            ax2.plot(nr["t"], nr["rev"], color=col, alpha=alpha, linewidth=lw, label=lbl2)
        rev_ideal = (w_min * t_full + 0.5 * (w_max - w_min) / duration * t_full * t_full) / (2.0 * np.pi)
        ax2.plot(t_full, rev_ideal, "k--", linewidth=1.8, alpha=0.8, label=f"Ideal integral ∫ω_cmd dt / 2π (min {rev_ideal.min():.2f} rev)")
        ax1.set_ylim(-ylim, ylim)
        ax1.set_ylabel("Pen Angular Velocity ω_x (rad/s)", fontweight="bold")
        ax1.set_title(
            f"Blind RLPD Out-of-Distribution Linear Ramp: {w_min:+.1f} → {w_max:+.1f} rad/s over {duration:.0f} s "
            f"({sum(r['steps']==steps for r in noisy_runs)}/{len(noisy_runs)} noisy completed)",
            fontsize=13,
            fontweight="bold",
        )
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper left", fontsize=9)
        ax2.set_xlabel(f"Time (s)  [OOD < -{TRAIN_MAX:.1f} | Trained -{TRAIN_MAX:.1f}..+{TRAIN_MAX:.1f} | OOD > +{TRAIN_MAX:.1f}]", fontweight="bold")
        ax2.set_ylabel("Cumulative Signed Revolutions", fontweight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper left", fontsize=9)
        plt.tight_layout()
        plt.savefig(trace_path)
        plt.close(fig)
        print("TRACE_PNG:", trace_path)

    W_CAM, H_CAM = 640, 340
    W_CHART, H_CHART = 800, 680
    HEADER_H, FOOTER_H = 68, 72
    W_TOT = W_CAM + W_CHART
    H_TOT = HEADER_H + 2 * H_CAM + FOOTER_H

    chart_bg, meta = make_chart_background(featured, steps=steps, w_min=w_min, w_max=w_max, width=W_CHART, height=H_CHART)
    f_title = load_font(22, bold=True)
    f_sub = load_font(15, bold=False)
    f_hud = load_font(18, bold=True)
    f_badge = load_font(16, bold=True)
    f_small = load_font(14, bold=True)

    out_mp4 = Path(args.output)
    if not out_mp4.is_absolute():
        out_mp4 = ROOT / out_mp4
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    n_frames = len(featured["close_frames"])
    total_out_frames = n_frames if featured["steps"] == steps else min(steps // STRIDE, n_frames + FPS * 2)

    writer = imageio.get_writer(str(out_mp4), fps=FPS, codec="libx264", quality=8, macro_block_size=None)
    contact_imgs = {}
    duration = steps * DT
    target_ts = [round(duration * frac) for frac in (2 / 30, 8 / 30, 15 / 30, 20 / 30, 26 / 30, 29 / 30)]

    for fi in range(total_out_frames):
        sim_idx = min(fi * STRIDE, featured["steps"] - 1)
        frame_idx = min(fi, n_frames - 1)
        dropped_now = (featured["steps"] < steps) and (fi >= n_frames - 1)

        canvas = Image.new("RGB", (W_TOT, H_TOT), (17, 20, 26))
        draw = ImageDraw.Draw(canvas)

        canvas.paste(Image.fromarray(featured["close_frames"][frame_idx]), (0, HEADER_H))
        canvas.paste(Image.fromarray(featured["top_frames"][frame_idx]), (0, HEADER_H + H_CAM))

        draw.rectangle([8, HEADER_H + 8, 224, HEADER_H + 34], fill=(17, 20, 26))
        draw.text((16, HEADER_H + 13), "Close-up (spin arrow)", fill=(230, 237, 247), font=f_small)
        draw.rectangle([8, HEADER_H + H_CAM + 8, 120, HEADER_H + H_CAM + 34], fill=(17, 20, 26))
        draw.text((16, HEADER_H + H_CAM + 13), "Top view", fill=(230, 237, 247), font=f_small)

        chart_img = Image.fromarray(chart_bg.copy())
        cd = ImageDraw.Draw(chart_img)
        if sim_idx >= 1:
            cd.line([tuple(p) for p in meta["ax1_pts"][: sim_idx + 1]], fill=(46, 204, 113), width=3)
            cd.line([tuple(p) for p in meta["ax2_pts"][: sim_idx + 1]], fill=(243, 156, 18), width=3)
        px_now = float(meta["ax1_pts"][sim_idx, 0])
        cd.line([(px_now, meta["ax1_ytop"]), (px_now, meta["ax1_ybot"])], fill=(255, 255, 255), width=2)
        cd.line([(px_now, meta["ax2_ytop"]), (px_now, meta["ax2_ybot"])], fill=(255, 255, 255), width=2)
        cx1, cy1 = meta["ax1_pts"][sim_idx]
        cd.ellipse([cx1 - 5, cy1 - 5, cx1 + 5, cy1 + 5], fill=(46, 204, 113), outline=(255, 255, 255))
        ccx1, ccy1 = meta["ax1_cmd_pts"][sim_idx]
        cd.ellipse([ccx1 - 5, ccy1 - 5, ccx1 + 5, ccy1 + 5], fill=(79, 195, 247), outline=(255, 255, 255))
        cx2, cy2 = meta["ax2_pts"][sim_idx]
        cd.ellipse([cx2 - 5, cy2 - 5, cx2 + 5, cy2 + 5], fill=(243, 156, 18), outline=(255, 255, 255))

        canvas.paste(chart_img, (W_CAM, HEADER_H))

        t_now = float(featured["t"][sim_idx])
        wx_c = float(featured["cmd"][sim_idx])
        wx_a = float(featured["wx_ema"][sim_idx])
        rev_now = float(featured["rev"][sim_idx])
        torq_now = float(featured["torq"][sim_idx])
        is_ood = abs(wx_c) > TRAIN_MAX

        draw.text((20, 12), f"ALLEX Blind RLPD — Continuous Linear OOD Ramp ({w_min:+.1f} → {w_max:+.1f} rad/s, {duration:.0f} s)", fill=(255, 255, 255), font=f_title)
        draw.text(
            (20, 42),
            f"100% Blind proprioception-only (with sensor noise)  |  Trained: [-{TRAIN_MAX:.1f}, +{TRAIN_MAX:.1f}] rad/s  |  Noisy completion: "
            f"{sum(r['steps']==steps for r in noisy_runs)}/{len(noisy_runs)}",
            fill=(170, 182, 202),
            font=f_sub,
        )

        if dropped_now:
            badge_txt, badge_bg = f"DROPPED @ t={featured['steps']*DT:.2f}s", (192, 57, 43)
        elif abs(wx_c) < 0.35:
            badge_txt, badge_bg = "ZERO-CROSSING REVERSAL", (212, 172, 13)
        elif is_ood:
            badge_txt, badge_bg = f"OOD EXTRAPOLATION ({wx_c:+.2f} rad/s)", (192, 57, 43)
        else:
            badge_txt, badge_bg = f"IN-DISTRIBUTION ({wx_c:+.2f} rad/s)", (39, 174, 96)
        draw.rounded_rectangle([W_TOT - 355, 16, W_TOT - 18, 52], radius=8, fill=badge_bg)
        draw.text((W_TOT - 340, 25), badge_txt, fill=(255, 255, 255), font=f_badge)

        fy = HEADER_H + 2 * H_CAM + 14
        draw.line([(0, HEADER_H + 2 * H_CAM), (W_TOT, HEADER_H + 2 * H_CAM)], fill=(58, 66, 82), width=2)
        draw.text((22, fy), f"Time: {t_now:5.2f} / {duration:5.2f} s", fill=(230, 237, 247), font=f_hud)
        draw.text((275, fy), f"Cmd ω_x: {wx_c:+6.2f} rad/s", fill=(79, 195, 247), font=f_hud)
        draw.text((545, fy), f"Actual ω_x: {wx_a:+6.2f} rad/s", fill=(46, 204, 113), font=f_hud)
        draw.text((845, fy), f"Signed Rev: {rev_now:+6.2f}", fill=(243, 156, 18), font=f_hud)
        draw.text((1110, fy), f"Motor Torque: {torq_now:4.1f}%", fill=(210, 218, 230), font=f_hud)
        draw.text(
            (22, fy + 30),
            f"OOD regions: |ω_cmd| > {TRAIN_MAX:.1f} rad/s   |   Zero-crossing reversal at t = {duration/2:.1f} s   |   Effort normalized by ALLEX joint limits",
            fill=(140, 154, 176),
            font=f_sub,
        )

        arr = np.asarray(canvas)
        writer.append_data(arr)
        for tt in target_ts:
            if tt not in contact_imgs and (fi >= min(tt * FPS, total_out_frames - 1)):
                contact_imgs[tt] = arr.copy()

    writer.close()
    print("OUT_MP4:", out_mp4, f"({out_mp4.stat().st_size / 1e6:.2f} MB, {total_out_frames} frames)")

    if args.filmstrip_png:
        sheet_path = Path(args.filmstrip_png)
        if not sheet_path.is_absolute():
            sheet_path = ROOT / sheet_path
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(3, 2, figsize=(16, 13.5), dpi=110)
        fig.suptitle(f"Blind RLPD OOD Linear Ramp ({w_min:+.1f} → {w_max:+.1f} rad/s, {duration:.0f} s) — Video Filmstrip", fontsize=14, fontweight="bold")
        for ax, tt in zip(axes.flat, target_ts):
            if tt in contact_imgs:
                ax.imshow(contact_imgs[tt])
            ax.set_title(f"t = {tt} s (cmd ω_x = {ramp_wx(min(int(tt / DT), steps - 1), steps, w_min, w_max):+.2f} rad/s)", fontsize=10.5, fontweight="bold")
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(sheet_path)
        plt.close(fig)
        print("FILMSTRIP_PNG:", sheet_path)


if __name__ == "__main__":
    main()
