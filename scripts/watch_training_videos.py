"""Render a labelled rollout video of a jax-baseline run whenever it saves a checkpoint.

Everything runs on the CPU: MuJoCo, the policy and, by default, Mesa's software renderer. A training run on the GPU
keeps all of its memory. Every checkpoint adds to ``--out-dir``:

- ``snapshot_<step>.mp4`` and ``.gif``: one clip from its first frame, with the reference pen as a translucent ghost
- ``metrics.json``: every clip of every snapshot, with rewards as fractions of their theoretical maximum

Examples::

    python scripts/watch_training_videos.py --run-dir runs/.../FlashSAC_01 --out-dir docs/videos/stage1 --once
    python scripts/watch_training_videos.py --run-dir runs/.../FlashSAC_01 --out-dir docs/videos/stage1 --poll-interval 60

The script can only show what the trainer writes. ``TrainingSession.run`` of jax-baseline calls ``save_params`` once,
after the last training step, so a run gives one snapshot until jax-baseline also saves during training.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TASK_ID = "AllexPenSpin-Gym-Play-v0"
MESA_EGL = Path("/usr/share/glvnd/egl_vendor.d/50_mesa.json")
FILES = ("arrays.npy", "tree.pkl")  # In the order in which jax-baseline writes them.
SETTLE_SECONDS = 30.0


def use_cpu_only(renderer: str) -> None:
    """Hide the GPU from every library. Must run before MuJoCo and JAX are imported."""
    os.environ["JAX_PLATFORMS"], os.environ["CUDA_VISIBLE_DEVICES"] = "cpu", ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ["MUJOCO_GL"] = "egl"
    if renderer == "cpu":
        if not MESA_EGL.is_file():
            raise SystemExit(f"Software rendering needs Mesa's EGL driver ({MESA_EGL}). --renderer gpu takes about 250 MiB of VRAM instead")
        os.environ["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(MESA_EGL)
        os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        os.environ.setdefault("EGL_LOG_LEVEL", "fatal")  # Mesa warns about every hardware device that it skips.
        os.environ.setdefault("LP_NUM_THREADS", "4")
    os.nice(10)  # The training run on this machine goes first.


# --- Checkpoints ----------------------------------------------------------------------------------
def signature(params_dir: Path) -> list[list[int]]:
    """Changes whenever the checkpoint is written again."""
    return [[stat.st_mtime_ns, stat.st_size] for stat in ((params_dir / name).stat() for name in FILES)]


def copy_checkpoint(params_dir: Path, run_json: Path | None, target: Path) -> list[list[int]] | None:
    """Copy a complete checkpoint to ``target`` and return its signature, or None while it is being written.

    jax-baseline overwrites the arrays in place and the tree after them, so a newer tree means a finished save.
    Other tools can copy the files in any order. Both files are therefore also accepted once they are old enough.
    """
    before = signature(params_dir)
    arrays_ns, tree_ns = before[0][0], before[1][0]
    if tree_ns < arrays_ns and time.time_ns() - arrays_ns < SETTLE_SECONDS * 1e9:
        return None
    (target / "params").mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(params_dir / name, target / "params" / name)
    if run_json is not None:
        shutil.copyfile(run_json, target / "run.json")
    return before if signature(params_dir) == before else None


def snapshot_steps(run_dir: Path, updates: int | None) -> int | None:
    """Environment steps after ``updates`` gradient steps, from the progress that the run has logged."""
    from allex_pen_spin.viz.scalars import load_run_scalars

    tags = ("progress/update_steps", "progress/env_steps")
    try:
        scalars = load_run_scalars(run_dir, tags=tags)
        logged, steps = (scalars[tag][1] for tag in tags)
    except (FileNotFoundError, KeyError):
        return None
    if updates is None or not logged[0] <= updates <= logged[-1]:
        return None
    return round(float(np.interp(updates, logged, steps)))


# --- Snapshots ------------------------------------------------------------------------------------
def render_snapshot(args: argparse.Namespace) -> dict[str, Any] | None:
    """Evaluate and record the latest checkpoint. None if there is no complete one."""
    import gymnasium as gym

    from allex_pen_spin.backends import gym_env
    from allex_pen_spin.viz.eval_policy import load_flashsac_policy, record_env_rollout, resolve_checkpoint_paths, run_env_rollout

    params_dir, run_json = resolve_checkpoint_paths(args.run_dir)
    with tempfile.TemporaryDirectory(prefix="allex_snapshot_") as scratch:
        saved = copy_checkpoint(params_dir, run_json, Path(scratch) / "run")
        if saved is None:
            return None
        try:
            policy = load_flashsac_policy(Path(scratch) / "run")
        except (EOFError, pickle.UnpicklingError):  # The tree is written in place as well.
            return None

    updates = policy.metadata["train_steps_count"]
    steps = snapshot_steps(params_dir.parent, updates)
    if steps is not None:
        name, label = f"snapshot_{steps:09d}", f"{steps / 1e6:.2f}M steps"
    elif updates is not None:
        name, label = f"snapshot_updates_{updates:08d}", f"{updates} updates"
    else:
        stamp = time.localtime(saved[0][0] / 1e9)
        name, label = time.strftime("snapshot_saved_%Y%m%d_%H%M%S", stamp), time.strftime("saved %H:%M:%S", stamp)

    gym_env.register("gymnasium")
    env = gym.make(TASK_ID, render_mode="rgb_array", render_width=args.width, render_height=args.height, show_ghost_target=True)
    inner = env.unwrapped
    if args.renderer == "cpu":  # Shadows and multisampling take two thirds of the time of the software renderer.
        inner.model.light_castshadow[:] = 0
        inner.model.vis.quality.offsamples = 0
    clips = {}
    try:
        if args.video_clip not in inner.library.names:
            raise SystemExit(f"Unknown clip {args.video_clip!r}, expected one of {inner.library.names}")
        for clip in inner.library.names:
            options = {
                "max_steps": inner.task_spec.timing.max_episode_steps, "seed": 0, "reset_options": {"clip": clip, "frame": 0},
            }  # fmt: skip
            if clip == args.video_clip:
                title = f"ALLEX {label}"
                result = record_env_rollout(env, policy, args.out_dir / name, fps=args.fps, title=title, save_metrics_json=False, **options)
                clips[clip] = result.metrics.to_dict()
            else:
                clips[clip] = run_env_rollout(env, policy, **options).to_dict()
    finally:
        env.close()

    rows = list(clips.values())
    total = sum(row["cum_reward"] for row in rows)
    return {
        "name": name,
        "env_steps": steps,
        "update_steps": updates,
        "checkpoint_signature": saved,
        "video_clip": args.video_clip,
        "completed_clips": sum(row["termination_reason"] == "clip_completed" for row in rows),
        # Weighted by time: all rewards over all steps taken, and over all steps of all clips.
        "reward_frac_of_max": total / sum(row["steps"] * row["max_step_reward"] for row in rows),
        "clip_return_frac_of_max": total / sum(row["max_possible_return"] for row in rows),
        "clips": clips,
    }


def print_snapshot(record: dict[str, Any], out_dir: Path) -> None:
    print(f"\n{record['name']}  (env steps {record['env_steps']}, updates {record['update_steps']})")
    print(f"{'clip':<10}{'steps':>10}{'return':>9}{'max':>8}{'quality':>9}{'of max':>8}{'spin':>7}  end")
    for clip, row in record["clips"].items():
        length = round(row["max_possible_return"] / row["max_step_reward"])
        print(
            f"{clip:<10}{row['steps']:>5}/{length:<4}{row['cum_reward']:>9.2f}{row['max_possible_return']:>8.2f}"
            f"{row['reward_frac_of_max']:>9.1%}{row['clip_return_frac_of_max']:>8.1%}{row['total_spin_rev']:>7.2f}  {row['termination_reason']}"
        )
    print(f"{'all clips':<36}{record['reward_frac_of_max']:>10.1%}{record['clip_return_frac_of_max']:>8.1%}")
    print(f"{record['completed_clips']}/{len(record['clips'])} clips completed. Video: {out_dir / record['name']}.mp4 and .gif", flush=True)


def load_history(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"snapshots": {}}


def save_record(record: dict[str, Any], out_dir: Path) -> None:
    history = load_history(out_dir)
    history["latest"] = record["name"]
    history["snapshots"][record["name"]] = record
    partial = out_dir / "metrics.json.partial"
    partial.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, out_dir / "metrics.json")


def watch(args: argparse.Namespace) -> int:
    """Take a snapshot of every new checkpoint until interrupted, or of the latest one with ``--once``."""
    from allex_pen_spin.viz.eval_policy import resolve_checkpoint_paths

    history = load_history(args.out_dir)
    known = [] if args.once else [record["checkpoint_signature"] for record in history["snapshots"].values()]
    interval, taken, message = min(args.poll_interval, 2.0) if args.once else args.poll_interval, 0, None
    deadline = time.monotonic() + 2 * SETTLE_SECONDS
    while True:
        status, record = "The checkpoint is being written", None
        try:
            if signature(resolve_checkpoint_paths(args.run_dir)[0]) in known:
                status = "Waiting for the next checkpoint"
            else:
                record = render_snapshot(args)
        except FileNotFoundError as error:
            status = f"No checkpoint yet: {error}"
        if record is not None:
            save_record(record, args.out_dir)
            print_snapshot(record, args.out_dir)
            known.append(record["checkpoint_signature"])
            taken += 1
            if args.once or taken == args.max_snapshots:
                return 0
            continue  # Another one can have arrived in the meantime.
        if args.once and (status.startswith("No checkpoint") or time.monotonic() > deadline):
            print(status, file=sys.stderr)
            return 1
        if status != message:
            print(status, flush=True)
            message = status
        time.sleep(interval)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True, help="jax-baseline run directory, which may not exist yet")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory of the videos and metrics.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Render the latest checkpoint and exit")
    mode.add_argument("--poll-interval", type=float, default=60.0, help="Seconds between two looks at the checkpoint")
    parser.add_argument("--max-snapshots", type=int, default=None, help="Exit after this many new snapshots")
    parser.add_argument("--video-clip", default="clip_001", help="Clip in the video. The metrics always cover all clips")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--renderer", choices=("cpu", "gpu"), default="cpu", help="gpu is faster and takes about 250 MiB of VRAM")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    use_cpu_only(args.renderer)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        return watch(args)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
