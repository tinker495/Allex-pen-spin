#!/usr/bin/env python3
"""Pure-synth Mimic, Blind DAgger and Blind RLPD side by side on one 30 s bidirectional pure-synth sweep.

    MUJOCO_GL=egl python scripts/render_3way_pure_synth.py

The sibling of ``render_3way_comparison.py``, whose drawing and scoring it reuses. ``compose_hub_chain`` stitches five
synthetic spins of ``cradle_hub_synth``, alternating CW and CCW, through the hold. The Mimic teacher tracks that
reference. The Blind students see neither clip nor pen and get the spin command ``(wx, 0, 0)`` of the same timeline.

The video shows one noise-free run per panel in ``timed`` mode, so that all panels change stage together. ``spin_stuck``
(a command unfollowed for 75 steps) does not end these runs, so a frozen pen stays visible as ``STALLED``. The step at
which the training task would have ended each run is reported separately. Every checkpoint is also scored in ``timed``
and ``gated`` mode (live hold gate), noise-free and with sensor noise over several seeds.

The spoke order was chosen with the teacher alone: see ``SPOKE_CHOICE``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import partial
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Configure CPU JAX and EGL before importing the rendering libraries.
import render_3way_comparison as base  # isort: split

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

hub, blind, ch = base.hub, base.blind, base.ch
ROOT, STEPS, DT, STRIDE, VIEW = base.ROOT, base.STEPS, base.DT, base.STRIDE, base.VIEW
Run, Stage = base.Run, base.Stage

HUB_DIR = hub.CLIP_DIR / "cradle_hub_synth"
SPOKES = tuple(f"synth_palm_spin_{name}" for name in ("cw", "ccw_med_u", "cw_mid", "ccw_fast_u", "cw_med"))
MOTIONS = dict(zip(SPOKES, ("CW fast", "CCW medium", "CW mid", "CCW fast", "CW medium"), strict=True))
SPOKE_CHOICE = (
    "Chosen with the Mimic teacher only. The suggested order (cw, ccw_fast_u, cw_mid, ccw_med_u, cw_med) loses the teacher "
    "at step 1095 without noise. This order has the same five motions with the two CCW spokes swapped."
)
MIMIC = "runs/synth_mimic"
DAGGER = ("runs/blind_dagger", "runs/blind_dagger/last")
RLPD = "runs/blind_rlpd"
MODES = ("timed", "gated")
SPIN_STUCK_STEPS = blind.PALM_CRADLE_HUB_CMD.cradle_bridge.max_spin_stall_steps
# A limit that no run reaches: the environment keeps counting stalled steps but never ends the episode on them.
NO_SPIN_STUCK = replace(blind.PALM_CRADLE_HUB_CMD, cradle_bridge=replace(blind.PALM_CRADLE_HUB_CMD.cradle_bridge, max_spin_stall_steps=10**9))
VIDEOS = ROOT / "docs/videos"
NAME = "allex_pure_synth_mimic_vs_dagger_vs_rlpd_30s"
PANEL_FILES = {"mimic": "puresynth30s_1_mimic.mp4", "dagger": "puresynth30s_2_dagger.mp4", "rlpd": "puresynth30s_3_rlpd.mp4"}
TITLE = "ALLEX Pen-Spinning \u2014 Same 30s Pure-Synth Bidirectional Sweep (noise-free)"


def build_timeline() -> tuple[ch.HubChain, list[Stage]]:
    """The reference clip of ``STEPS`` steps, and its stages. A bridge out of the cradle already counts as the spin."""
    manifest = ch.CradleHubManifest.load(HUB_DIR)
    chain = ch.compose_hub_chain(SPOKES, manifest, hub.DWELL_FRAMES, hub.kinematic_model(), STEPS + 1)
    stages: list[Stage] = []
    for name, part in zip(chain.phase_names, chain.segment_slices, strict=True):
        omega = tuple(float(v) for v in chain.omega_cmd_palm[part.start])
        motion = name.removeprefix("bridge_out_") if any(omega) else ch.PALM_CRADLE_HUB_CLIP
        end = min(part.stop, STEPS)
        if stages and stages[-1].motion == motion:
            stages[-1] = Stage(stages[-1].start, end, stages[-1].label, motion, omega)
        else:
            label = f"{MOTIONS[motion]} {abs(omega[0]):.1f}" if motion in MOTIONS else "Hold"
            stages.append(Stage(part.start, end, label, motion, omega))
    if stages[0].start != 0 or stages[-1].end != STEPS or any(a.end != b.start for a, b in pairwise(stages)):
        raise ValueError("The stages do not cover the sweep")
    return chain, stages


# --- Rollouts -------------------------------------------------------------------------------------------
def run_mimic(chain: ch.HubChain, stages: list[Stage], size=None, noise_seed: int | None = None) -> tuple[Run, int | None]:
    policy, run = base.load_flashsac_policy(ROOT / MIMIC), Run(MIMIC)
    with tempfile.TemporaryDirectory(prefix="puresynth30s_") as scratch:
        hub.write_library(Path(scratch), {chain.clip.name: chain}, "cradle_chain")
        env = hub.make_env(scratch, chain.clip.name, obs_noise=noise_seed is not None, show_ghost_target=True, **base.render_options(size))
        obs, _ = env.reset(seed=noise_seed or 0)
        axis = env.get_state().pen_axis_palm[0].copy()
        if size:
            base.capture(env, run)
        for step in range(STEPS):
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            command = stages[base.stage_at(stages, step)].command(None)
            axis = base.finish_step(env, run, axis, command, False, terminated, size is not None)
            if terminated or truncated:
                break
        env.close()
    return run, None


def run_blind(checkpoint: str, stages: list[Stage], mode: str, size=None, noise_seed: int | None = None) -> tuple[Run, int | None]:
    """From the ready grasp. Also returns the number of steps after which ``spin_stuck`` would have ended the run."""
    policy, run = base.load_flashsac_policy(ROOT / checkpoint), Run(checkpoint, None, mode)
    noise = {} if noise_seed is None else {"obs_noise": True, "pos_jitter_m": 0.001, "yaw_jitter_rad": 0.02}
    first = (stages[0].command(None), 0.0, 0.0)
    env = base.blind_eval.make_env(
        base.blind_eval.PLAY_ENV, horizon=STEPS + 1, fixed_omega_cmd=first, cmd_spec=NO_SPIN_STUCK, **noise, **base.render_options(size)
    )
    if env.options.actor_obs_dim != blind.BLIND_ACTOR_DEFAULT_OBS_DIM or env.obs_noise != (noise_seed is not None):
        raise ValueError("Not the Blind task that this comparison is about")
    env.show_spin_axis = True
    obs, _ = env.reset(seed=noise_seed or 0)
    axis = env.get_state().pen_axis_palm[0].copy()
    if size:
        base.capture(env, run)
    starts, stuck = {stage.start: stage for stage in stages[1:]}, None
    for step in range(STEPS):
        if step in starts:
            command = (starts[step].command(None), 0.0, 0.0)
            if mode == "gated":
                env.set_omega_cmd(command)
            else:
                env.fixed_omega_cmd = command
                env.request_omega_cmd(command, via_cradle=False)
            obs = env._observe()
        told, waiting = float(env.omega_cmd_palm[0]), bool(env.commands.bridging[0] and np.any(env.commands.pending_omega_cmd_palm[0]))
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        if stuck is None and env.commands.spin_stall_steps[0] >= SPIN_STUCK_STEPS:
            stuck = step + 1
        axis = base.finish_step(env, run, axis, told, waiting, terminated, size is not None)
        if terminated:
            break
        if truncated:
            raise RuntimeError("The episode is shorter than the sweep")
    env.close()
    return run, stuck


# --- Metrics --------------------------------------------------------------------------------------------
def evaluate(run: Run, stuck: int | None, stages: list[Stage]) -> dict:
    result = base.score(run, stages)
    stalled = sum(base.Column("", (0, 0, 0), ("", ""), "", run, base.signed_rev(run, stages), np.array(()), "").status(k, stages)[0] == "STALLED" for k in range(1, run.steps))
    return result | {"stalled_s": stalled * DT, "spin_stuck_at_step": stuck, "passes_with_spin_stuck": result["survived"] and stuck is None}


def _use_mimic(checkpoint: str) -> None:
    """Also the initializer of the worker processes, which import this module again and would keep the default."""
    global MIMIC
    MIMIC = checkpoint


def _job(job: tuple) -> dict:
    checkpoint, chain, stages, mode, seed = job
    run, stuck = run_mimic(chain, stages, noise_seed=seed) if checkpoint == MIMIC else run_blind(checkpoint, stages, mode, noise_seed=seed)
    return evaluate(run, stuck, stages) | {"noise_seed": seed}


def summarize_noise(rows: list[dict], stages: list[Stage]) -> dict:
    segments = []
    for index, stage in enumerate(stages):
        mine = [r["segments"][index] for r in rows]
        turns = [s["signed_net_rev"] for s in mine if "signed_net_rev" in s]
        segments.append({
            "label": stage.label, "motion": stage.motion, "runs_that_keep_the_pen_to_its_end": sum(s["outcome"] == "completed" for s in mine),
            "runs_that_reach_it": len(turns), "mean_signed_net_rev_of_those": float(np.mean(turns)) if turns else None,
        })  # fmt: skip
    waits = [sum(s.get("steps_waiting_for_gate", 0) for s in r["segments"]) for r in rows]
    return {
        "runs_delayed_by_gate": sum(w > 0 for w in waits), "max_steps_waiting_for_gate": max(waits),
        "runs": len(rows), "survived": sum(r["survived"] for r in rows), "passes_with_spin_stuck": sum(r["passes_with_spin_stuck"] for r in rows),
        "median_survived_s": float(np.median([r["survived_s"] for r in rows])), "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_signed_net_rev": float(np.mean([r["signed_net_rev"] for r in rows])), "mean_stalled_s": float(np.mean([r["stalled_s"] for r in rows])),
        "survived_steps": [r["steps"] for r in rows], "spin_stuck_at_step": [r["spin_stuck_at_step"] for r in rows],
        "ends": {end: sum(r["end"] == end for r in rows) for end in sorted({r["end"] for r in rows})}, "segments": segments,
    }  # fmt: skip


# --- Video ----------------------------------------------------------------------------------------------
def record(chain: ch.HubChain, stages: list[Stage], job: tuple[str, str]) -> tuple[Run, int | None]:
    """One noise-free rollout with its images. They go to a file, because they are too large to send between processes."""
    checkpoint, frames_path = job
    run, stuck = run_mimic(chain, stages, VIEW) if checkpoint == MIMIC else run_blind(checkpoint, stages, "timed", VIEW)
    np.save(frames_path, np.stack(run.frames))
    run.frames = []
    return run, stuck


def make_column(kind: str, run: Run, stages: list[Stage], noise: dict, frames_path: str) -> base.Column:
    title, color = {
        "mimic": ("1. Mimic \u2014 Pure-Synth Teacher (privileged)", (37, 99, 235)),
        "dagger": ("2. Blind DAgger \u2014 100% Blind, supervised", (180, 95, 6)),
        "rlpd": ("3. Blind RLPD \u2014 100% Blind, FlashSAC+RLPD", (4, 120, 87)),
    }[kind]
    smooth, alpha, value = [], blind.BlindRewardSpec().omega_ema_alpha, 0.0
    for wx in run.wx:
        value += alpha * (wx - value)
        smooth.append(value)
    kept = f"{noise['survived']}/{noise['runs']} keep pen 30 s"
    if kind == "mimic":
        note = f"sees pen pose + reference clip  |  with sensor noise: {kept}"
        marker = "green: reference pen"
    else:
        note = f"joints + spin command only  |  noisy seeds: {kept}, {noise['passes_with_spin_stuck']}/{noise['runs']} also never stuck"
        marker = "arrow: commanded spin axis"
    return base.Column(title, color, (f"closeup  ({marker})", "top view"), note, run, base.signed_rev(run, stages), np.array(smooth), frames_path)


def encode(path: Path, columns: list[base.Column], stages: list[Stage]) -> dict:
    wide = len(columns) == 1
    width = 2 * VIEW[0] if wide else len(columns) * VIEW[0]
    height = base.HEADER + base.TITLE + base.HUD + VIEW[1] * (1 if wide else 2)
    frames = [np.load(column.frames_path, mmap_mode="r") for column in columns]
    made = Path(columns[0].frames_path).with_name(path.name)
    with imageio.get_writer(
        str(made), fps=round(1 / (STRIDE * DT)), codec="libx264", pixelformat="yuv420p", quality=None, macro_block_size=None,
        output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
    ) as writer:  # fmt: skip
        for step in range(0, STEPS + 1, STRIDE):
            image = Image.new("RGB", (width, height), base.INK)
            base.draw_header(ImageDraw.Draw(image), width, step, stages, TITLE)
            for index, column in enumerate(columns):
                base.draw_column(image, frames[index], index * VIEW[0], column, step, stages, wide)
            for index in range(1, len(columns)):
                ImageDraw.Draw(image).line((index * VIEW[0], base.HEADER, index * VIEW[0], height), fill=base.INK, width=4)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mimic", default=MIMIC, help="teacher checkpoint")
    parser.add_argument("--dagger", nargs="+", default=list(DAGGER), help="student snapshots, of which the video shows the best")
    parser.add_argument("--rlpd", "--rlpd-checkpoint", dest="rlpd_checkpoint", default=RLPD, help="RLPD checkpoint shown in the video")
    parser.add_argument("--noise-seeds", type=int, default=20, help="runs with sensor noise per checkpoint and mode")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=VIDEOS)
    args = parser.parse_args()
    _use_mimic(args.mimic)
    chain, stages = build_timeline()
    for stage in stages:
        print(f"{stage.start:5d}-{stage.end:<5d} {stage.label:18s} cmd wx {stage.command(None):+.2f}", flush=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    seeds = [None, *range(100, 100 + args.noise_seeds)]
    students = dict.fromkeys((*args.dagger, args.rlpd_checkpoint))
    cases = [(MIMIC, "reference")] + [(name, mode) for name in students for mode in MODES]
    with tempfile.TemporaryDirectory(prefix="puresynth30s_") as scratch, ProcessPoolExecutor(args.workers, mp.get_context("spawn"), _use_mimic, (args.mimic,)) as executor:
        rows = list(executor.map(_job, [(name, chain, stages, mode, seed) for name, mode in cases for seed in seeds]))
        scores: dict[str, dict] = {}
        for index, (name, mode) in enumerate(cases):
            clean, *noisy = rows[index * len(seeds) : (index + 1) * len(seeds)]
            scores.setdefault(name, {})[mode] = {"clean": clean, "noisy": summarize_noise(noisy, stages)}
            row, noise = clean, scores[name][mode]["noisy"]
            print(f"{name:40s} {mode:9s} clean {row['steps']:4d} net {row['signed_net_rev']:+6.2f} stuck@{row['spin_stuck_at_step']!s:5s} {row['end']:22s}"
                  f" | noisy {noise['survived']}/{noise['runs']} (rule {noise['passes_with_spin_stuck']}) median {noise['median_survived_s']:.1f}s net {noise['mean_signed_net_rev']:+.2f}", flush=True)  # fmt: skip
        if not scores[MIMIC]["reference"]["clean"]["survived"]:
            print("The teacher failed, so there is no reference to compare with")
            return 1
        # The DAgger snapshot that keeps the pen longer in the video's run, then over the noisy seeds.
        dagger = max(args.dagger, key=lambda n: (scores[n]["timed"]["clean"]["steps"], scores[n]["timed"]["noisy"]["mean_steps"]))
        chosen = {"mimic": MIMIC, "dagger": dagger, "rlpd": args.rlpd_checkpoint}
        paths = {kind: str(Path(scratch) / f"{kind}.npy") for kind in chosen}
        recorded = dict(zip(chosen, executor.map(partial(record, chain, stages), [(chosen[k], paths[k]) for k in chosen]), strict=True))
        panels, columns = {}, {}
        for kind, (run, stuck) in recorded.items():
            mode = "reference" if kind == "mimic" else "timed"
            panels[kind] = evaluate(run, stuck, stages)
            if (panels[kind]["steps"], panels[kind]["spin_stuck_at_step"]) != (scores[chosen[kind]][mode]["clean"]["steps"], scores[chosen[kind]][mode]["clean"]["spin_stuck_at_step"]):
                raise RuntimeError(f"{kind}: the rendered run differs from the scored one")
            columns[kind] = make_column(kind, run, stages, scores[chosen[kind]][mode]["noisy"], paths[kind])
        targets = [(output / PANEL_FILES[kind], [columns[kind]]) for kind in columns]
        targets.append((output / f"{NAME}.mp4", list(columns.values())))
        videos = list(executor.map(encode, [t[0] for t in targets], [t[1] for t in targets], [stages] * len(targets)))
    content = {
        "horizon_steps": STEPS, "control_dt": DT, "hub": hub.relative(HUB_DIR), "spokes": SPOKES, "spoke_choice": SPOKE_CHOICE,
        "dwell_frames": hub.DWELL_FRAMES, "video_checkpoints": chosen, "video_command_mode": "timed",
        "definitions": {
            "command": "(wx, 0, 0) rad/s in the palm frame, wx = command of the reference chain",
            "timed": "the command changes exactly on the timeline; the live hold gate is bypassed",
            "gated": "set_omega_cmd of the task; a new spin waits until the gate has verified the hold",
            "signed_net_rev": "turns about the palm normal, positive in the commanded direction; 0 is counted during holds",
            "survived": "the pen is kept for all steps; spin_stuck does not end these runs",
            "passes_with_spin_stuck": f"survived, and no command unfollowed for {SPIN_STUCK_STEPS} consecutive steps, which ends a training episode",
            "stalled": f"under {base.STALL_SHARE:.0%} of the commanded turn in the last {base.STALL_WINDOW * DT:.0f} s of a spin stage",
            "noise_check": "sensor noise of training; students also start with up to 1 mm and 0.02 rad pen displacement",
            "mimic_limits": "the teacher also ends when the pen strays from the reference, the students only when they lose it",
        },
        "timeline": [asdict(stage) | {"omega_cmd_x_rad_s": stage.command(None)} for stage in stages],
        "panels": panels, "scores": scores, "videos": videos,
    }  # fmt: skip
    (output / f"{NAME}_metrics.json").write_text(json.dumps(content, indent=2) + "\n")
    for video in videos:
        print(video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
