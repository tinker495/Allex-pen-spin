"""Evaluate FlashSAC or compatible DAgger actors in Isaac Lab, one fresh process per engine.

Use a configured Isaac Lab interpreter and select Newton (default), PhysX or both.
Mimic uses the multi-axis Play library unless a base task is requested. For a blind
policy pass e.g. --task AllexPenSpin-BlindCradleHub-IsaacLab-Newton-Play-v0
and --checkpoint runs/blind_rlpd.
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allex_pen_spin.backends.gym_env.reactive_tasks import VARIANTS
from allex_pen_spin.backends.isaaclab_env.register import MIMIC_VARIANTS
from allex_pen_spin.backends.isaaclab_env.video import TargetMarkers, _camera, _Recorder
from allex_pen_spin.core.blind_spec import (
    BLIND_ACTOR_CURRENT_DIM,
    BLIND_ACTOR_DEFAULT_OBS_DIM,
    BLIND_ACTOR_STEP_DIM,
    BLIND_DEFAULT_HISTORY_LEN,
    blind_actor_obs_dim,
)
from allex_pen_spin.paths import DOCS_DIR, REPO_ROOT

DEFAULT_RUN = REPO_ROOT / "runs/mimic"
ENGINES = ("PhysX", "Newton")
_ENGINE_CANONICAL = {"physx": "PhysX", "newton": "Newton", "both": "both"}


def _parse_engine(value: str) -> str:
    key = value.strip().lower()
    if key not in _ENGINE_CANONICAL:
        raise argparse.ArgumentTypeError(
            f"invalid choice: {value!r} (choose from 'Newton', 'PhysX', 'both'; case-insensitive)"
        )
    return _ENGINE_CANONICAL[key]


def _split_isaaclab_task(task: str) -> tuple[str, str, str]:
    """Return ``(variant, source_engine, play_suffix)`` for any registered Mimic or Blind Isaac Lab task."""
    for source in ENGINES:
        for suffix in ("", "-Play"):
            for variant in (*MIMIC_VARIANTS, *VARIANTS):
                prefix = f"{variant}-" if variant else ""
                if task == f"AllexPenSpin-{prefix}IsaacLab-{source}{suffix}-v0":
                    return variant, source, suffix
    valid = ", ".join((*filter(None, MIMIC_VARIANTS), *VARIANTS))
    raise ValueError(f"Unknown Isaac Lab task {task!r}. Variants: {valid} (or bare AllexPenSpin-IsaacLab-<Engine>[-Play]-v0)")


def is_reactive_task(task: str | None) -> bool:
    """Return True if ``task`` is a Feel-to-Grasp Blind reactive Isaac Lab task (vs. Mimic clip tracking)."""
    if not task:
        return False
    variant, _, _ = _split_isaaclab_task(task)
    return variant in VARIANTS


def task_for_engine(task, engine):
    """Resolve a registered Mimic or Blind Isaac Lab task without importing Kit or starting a simulator."""
    canonical = _ENGINE_CANONICAL.get(str(engine).strip().lower())
    if canonical not in ENGINES:
        raise ValueError(f"Unknown engine {engine!r}")
    variant, _, suffix = _split_isaaclab_task(task)
    prefix = f"{variant}-" if variant else ""
    return f"AllexPenSpin-{prefix}IsaacLab-{canonical}{suffix}-v0"


def _omega(value):
    try:
        vector = tuple(float(v) for v in value.split(","))
    except ValueError:
        vector = ()
    if len(vector) != 3 or not all(map(math.isfinite, vector)):
        raise argparse.ArgumentTypeError("expected three finite comma-separated components, e.g. 2.5,0,0")
    return vector


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        "--engines",
        type=_parse_engine,
        nargs="+",
        default=["Newton"],
        metavar="{Newton,PhysX,both}",
        help="Isaac Lab physics engine (default: Newton; accepts newton, physx, both)",
    )
    parser.add_argument("--checkpoint", type=Path, help="FlashSAC/DAgger run or params directory")
    parser.add_argument(
        "--task",
        "--env",
        help="Isaac Lab task ID (Mimic e.g. AllexPenSpin-MultiAxis-IsaacLab-Newton-v0 or Blind reactive e.g. AllexPenSpin-BlindCradleHub-IsaacLab-Newton-Play-v0)",
    )
    parser.add_argument("--episodes", type=int, default=1, help="Consecutive seeds per engine")
    parser.add_argument("--seed", type=int, default=0, help="First reactive episode seed")
    parser.add_argument("--steps", type=int, default=400, help="Step limit per reactive episode")
    parser.add_argument("--fixed-omega", type=_omega, metavar="X,Y,Z", help="Palm rad/s, e.g. --fixed-omega=-2.5,0,0")
    parser.add_argument("--clips", nargs="+", help="Defaults to the whole verified motion library")
    video = parser.add_mutually_exclusive_group()
    video.add_argument("--no-video", action="store_true")
    video.add_argument("--record-video", action="store_true", help="Save H.264 MP4 + GIF per seed (default on for clips)")
    parser.add_argument("--video-clip", default="clip_001")
    parser.add_argument("--out-dir", type=Path, default=DOCS_DIR / "videos")
    parser.add_argument("--prefix")
    parser.add_argument("--spin-axis-w", type=float, nargs=3, metavar=("X", "Y", "Z"))
    args = parser.parse_args(argv)
    args.engine = "both" if len(set(args.engine)) > 1 else args.engine[0]
    if args.episodes < 1 or args.steps < 1 or args.seed < 0:
        parser.error("--episodes and --steps must be positive, --seed must be nonnegative")
    if args.task:
        try:
            variant, _, _ = _split_isaaclab_task(args.task)
        except ValueError as error:
            parser.error(str(error))
        if variant in VARIANTS:
            if not args.checkpoint:
                parser.error("--task requires --checkpoint")
            if args.clips or args.spin_axis_w:
                parser.error("--clips and --spin-axis-w are for Mimic clip tasks. Use --fixed-omega for Blind reactive tasks.")
            args.prefix = args.prefix or variant.lower()
            args.no_video = not args.record_video
        else:
            if args.fixed_omega is not None:
                parser.error("--fixed-omega requires a Blind reactive --task")
            if args.clips and not args.no_video and args.video_clip not in args.clips:
                parser.error("Include --video-clip in --clips or pass --no-video")
            default_prefix = "mimic" if variant else "mimic_base"
            args.prefix = args.prefix or default_prefix
            args.checkpoint = args.checkpoint or DEFAULT_RUN
    else:
        if args.fixed_omega is not None:
            parser.error("--fixed-omega requires a Blind reactive --task")
        if args.clips and not args.no_video and args.video_clip not in args.clips:
            parser.error("Include --video-clip in --clips or pass --no-video")
        args.prefix = args.prefix or "mimic"
        args.checkpoint = args.checkpoint or DEFAULT_RUN
    return args


def _load_video_encoder(*, require_h264=False):
    """Use only mjlab's bundled FFmpeg if the Isaac Lab environment lacks it."""
    if require_h264 and importlib.util.find_spec("imageio") is None:
        raise RuntimeError("H.264 recording requires imageio in the Isaac Lab environment")
    if importlib.util.find_spec("imageio_ffmpeg") is not None:
        return
    sibling = Path(sys.prefix).with_name("mjlab")
    packages = sysconfig.get_path("purelib", vars={"base": str(sibling)})
    if (Path(packages) / "imageio_ffmpeg").is_dir():
        sys.path.append(packages)
        try:
            import imageio_ffmpeg  # noqa: F401
        finally:
            sys.path.remove(packages)
    elif require_h264:
        raise RuntimeError("H.264 recording requires imageio-ffmpeg in the Isaac Lab or sibling mjlab environment")
    else:
        print("imageio-ffmpeg unavailable, using the shared OpenCV fallback", flush=True)


class SpinRecorder(_Recorder):
    """Read the transition before Isaac resets the pen, changes the command and clears the outcome."""

    def start(self, env, seed, record_video):
        from allex_pen_spin.viz.eval_policy import start_rollout

        self.rollout = start_rollout(env)
        self.frames = []
        self.seed = seed
        self.record_video = record_video
        if record_video and self.markers is None:
            from isaaclab.sim.utils.stage import get_current_stage

            self.markers = TargetMarkers(get_current_stage(), ghost=False, arrow=True)
            self.camera = _camera(env)

    @property
    def steps(self):
        return self.rollout.steps

    def capture(self, env):
        episode = self.rollout
        episode.record_transition(
            env, env.reward_buf.item(), bool(env.reset_terminated.item()), bool(env.reset_time_outs.item())
        )
        if self.record_video:
            spin = env.command_manager.get_term("spin")
            position = spin.pen.data.root_link_pose_w.torch[0, :3].cpu().numpy()
            self.markers.update_command(position, episode.telemetry["omega_cmd"])
            env.sim.render()
            frame = self.markers.capture(self.camera)
            self.frames.append(episode.draw_hud(frame, f"{self.title}  |  seed {self.seed}"))


def _stem(args, engine):
    return args.out_dir / f"{args.prefix}_isaaclab_{engine.lower()}"


def configure_spin(spin, policy, args):
    """Match the trained blind actor interface during evaluation."""
    num_taps, remainder = divmod(policy.actor_dim - BLIND_ACTOR_CURRENT_DIM, BLIND_ACTOR_STEP_DIM)
    if num_taps < 1 or remainder:
        raise ValueError(
            f"Expected a blind actor with num_taps * {BLIND_ACTOR_STEP_DIM} + {BLIND_ACTOR_CURRENT_DIM} inputs "
            f"({BLIND_ACTOR_DEFAULT_OBS_DIM} for default H={BLIND_DEFAULT_HISTORY_LEN}), got {policy.actor_dim}"
        )
    meta_history = policy.metadata.get("history") if isinstance(policy.metadata, dict) else None
    if isinstance(meta_history, int) and meta_history >= 1 and blind_actor_obs_dim(meta_history) == policy.actor_dim:
        spin.history_len = meta_history
    elif policy.actor_dim == BLIND_ACTOR_DEFAULT_OBS_DIM:
        spin.history_len = BLIND_DEFAULT_HISTORY_LEN
    else:
        spin.history_len = num_taps
    if args.fixed_omega is not None:
        spin.fixed_omega_cmd = args.fixed_omega


def _episode_row(metrics, *, task, engine, seed):
    return {
        "task": task,
        "engine": engine,
        "seed": seed,
        "steps": metrics.steps,
        "return": metrics.cum_reward,
        "max_step_reward": metrics.max_step_reward,
        "reward_frac_of_max": metrics.reward_frac_of_max,
        "reward_pct_of_max": 100 * metrics.reward_frac_of_max,
        "signed_spin_rev": metrics.signed_spin_rev,
        "spin_rev": metrics.total_spin_rev,
        "mean_spin_rate_rad_s": metrics.mean_spin_rate_rad_s,
        "omega_cmd_rad_s": metrics.omega_cmd_rad_s,
        "omega_err_rad_s": metrics.omega_err_rad_s,
        "peak_vel_ratio": metrics.peak_vel_ratio,
        "mean_abs_torque_norm": metrics.mean_abs_torque_norm,
        "termination_reason": metrics.termination_reason if metrics.terminated or metrics.truncated else "step_limit",
    }


def _format_row(row):
    def number(key, spec=".4f"):
        return format(row[key], spec) if row[key] is not None else "—"

    return " | ".join((
        row["engine"], str(row["seed"]), str(row["steps"]), number("return"), number("reward_frac_of_max", ".2%"),
        number("signed_spin_rev", "+.4f"), number("spin_rev"), number("mean_spin_rate_rad_s", "+.4f"),
        number("omega_err_rad_s"), number("peak_vel_ratio"), number("mean_abs_torque_norm"), row["termination_reason"],
    ))


def write_summary(args, rows):
    stem = _stem(args, args.engine)
    stem.parent.mkdir(parents=True, exist_ok=True)
    summary = {"checkpoint": str(args.checkpoint), "step_limit": args.steps, "episodes": rows}
    table = [
        f"## {args.task.split('-')[1]} · {args.steps} step limit",
        "",
        (
            "Engine | Seed | Steps | Return | %max | signed_spin_rev | spin_rev | mean_spin_rate_rad_s | "
            "omega_err_rad_s | peak_vel_ratio | mean_abs_torque_norm | End"
        ),
        "---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---",
        *map(_format_row, rows),
    ]
    markdown = "\n".join(table) + "\n"
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    Path(f"{stem}.md").write_text(markdown, encoding="utf-8")
    print(f"\n{markdown}\n{stem}.json\n{stem}.md", flush=True)


def evaluate_spin(args, policy):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    from allex_pen_spin.backends.isaaclab_env import register

    register()
    task = task_for_engine(args.task, args.engine)
    cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
    cfg.seed = args.seed
    configure_spin(cfg.commands.spin, policy, args)
    recorder = SpinRecorder(args.engine, f"ALLEX  |  {task}", None)
    cfg.recorders = recorder.recorder_cfg()
    env = gym.make(task, cfg=cfg).unwrapped
    env.render_enabled = False  # Capture once after placing the USD arrow.
    rows = []
    start = time.monotonic()
    try:
        if args.engine.lower() not in env.sim.physics_manager.__name__.lower():
            raise RuntimeError(f"Unexpected physics manager: {env.sim.physics_manager}")
        spin = env.command_manager.get_term("spin")
        with torch.inference_mode():
            for seed in range(args.seed, args.seed + args.episodes):
                # The spin task uses a separate generator, independent of Isaac's Torch seed.
                spin.rng = np.random.default_rng(seed)
                obs, _ = env.reset(seed=seed)
                recorder.start(env, seed, args.record_video)
                for step in range(1, args.steps + 1):
                    action = torch.as_tensor(policy(obs["policy"]), device=env.device)
                    obs, _, terminated, truncated, _ = env.step(action)
                    if (terminated | truncated).item():
                        break
                if recorder.steps != step:
                    raise RuntimeError(f"Expected {step} scored transitions, got {recorder.steps}")
                row = _episode_row(
                    recorder.rollout.metrics(), task=task, engine=args.engine, seed=seed
                )
                if args.record_video:
                    output = Path(f"{_stem(args, args.engine)}_seed{seed:03d}")
                    row["mp4"], row["gif"] = map(str, recorder.save(env, output))
                rows.append(row)
                print(f"[{len(rows)}/{args.episodes}, {time.monotonic() - start:.1f}s] {_format_row(row)}", flush=True)
    finally:
        if recorder.markers is not None:
            recorder.markers.close()
        env.close()
    return rows


def run(args):
    from allex_pen_spin.backends.isaaclab_env.video import evaluate
    from allex_pen_spin.viz.eval_policy import load_flashsac_policy

    policy = load_flashsac_policy(args.checkpoint, backend="numpy")
    print(f"Using {policy.metadata}", flush=True)
    reactive = is_reactive_task(args.task)
    if not args.no_video:
        _load_video_encoder(require_h264=reactive)
    if reactive:
        write_summary(args, evaluate_spin(args, policy))
        return
    output = None
    if not args.no_video:
        output = args.out_dir / f"{args.prefix}_isaaclab_{args.engine.lower()}_{args.video_clip}"
    resolved_task = task_for_engine(args.task or "AllexPenSpin-MultiAxis-IsaacLab-Newton-v0", args.engine)
    title = f"FlashSAC  |  mjlab to Isaac Lab {args.engine}  |  {resolved_task}"
    eval_kwargs = {
        "variant": _split_isaaclab_task(resolved_task)[0],
        "clips": args.clips,
        "video_clip": args.video_clip,
        "output": output,
        "title": title,
        "spin_axis_w": args.spin_axis_w,
    }
    rows = evaluate(args.engine, policy, **eval_kwargs)
    start = time.monotonic()
    table = [
        (
            "Clip | Steps | Completed | Reward | % of Theoretical Max | SpinRev | Mean PosErr (mm) | "
            "Mean AxisErr (deg) | % of Clip Max | End"
        ),
        "---|---:|:---:|---:|---:|---:|---:|---:|---:|---",
    ]
    for i, row in enumerate(rows, start=1):
        completed = "yes" if row.reason == "clip_completed" else "no"
        line = (
            f"{row.clip} | {row.steps}/{row.horizon} | {completed} | {row.reward:.5f} | "
            f"{row.reward_frac_of_max:.2%} | {row.spin_rev:.4f} | {row.mean_pos_mm:.2f} | "
            f"{row.mean_axis_deg:.2f} | {row.clip_return_frac_of_max:.2%} | {row.reason}"
        )
        table.append(line)
        print(f"[{args.engine} {i}, {time.monotonic() - start:.1f}s] {line}", flush=True)
    print(f"\n{title}\n" + "\n".join(table), flush=True)


def main():
    args = parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"  # Checkpoint deserialization imports JAX even for NumPy inference.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if args.engine == "both":
        # Kit shuts down the interpreter on close. Never share physics registrations.
        reactive = is_reactive_task(args.task)
        rows = []
        for engine in ENGINES:
            subprocess.run([sys.executable, "-u", *sys.argv, "--engine", engine], check=True)
            if reactive:
                report = Path(f"{_stem(args, engine)}.json")
                rows.extend(json.loads(report.read_text(encoding="utf-8"))["episodes"])
        if reactive:
            write_summary(args, rows)
        return

    sys.argv = sys.argv[:1]
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0", enable_cameras=not args.no_video).app
    try:
        run(args)
    except BaseException:
        import traceback

        traceback.print_exc()
        app.close(exit_code=1)
        raise
    else:
        app.close()


if __name__ == "__main__":
    main()
