"""Unified evaluation and HUD-annotated MP4 + GIF recording CLI for ALLEX Pen-Spinning.

Supports Gymnasium (CPU MuJoCo) and mjlab backends with four policy modes:
- ``zero``: zero residual actions (tracks reference pose/motion under residual_ref mode)
- ``openloop``: deterministic zero-residual / clip replay without observation noise
- ``random``: seeded uniform random actions in [-1, 1]
- ``checkpoint``: deterministic ``tanh(mean)`` rollout of a saved ``jax-baseline`` FlashSAC checkpoint
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from allex_pen_spin import paths
from allex_pen_spin.core import allex_hand as hand
from allex_pen_spin.registration import register_all
from allex_pen_spin.viz.eval_policy import load_flashsac_policy, record_env_rollout

DEFAULT_ENVS = {
    "gymnasium": "AllexPenSpin-Gym-Play-v0",
    "mjlab": "AllexPenSpin-Mjlab-Play-v0",
}


def _build_env(args: argparse.Namespace) -> Any:
    task_id = args.env or DEFAULT_ENVS[args.backend]
    if args.backend == "gymnasium":
        import gymnasium as gym

        register_all("gymnasium")
        make_kwargs: dict[str, Any] = {
            "render_mode": "rgb_array",
            "camera_name": args.camera,
            "render_width": args.width,
            "render_height": args.height,
        }
        if args.mode == "openloop":
            make_kwargs["obs_noise"] = False
            make_kwargs["fixed_start_frame"] = args.frame if args.frame is not None else 0
        if args.clip:
            make_kwargs["fixed_clip"] = args.clip
        return gym.make(task_id, **make_kwargs)

    if args.backend == "mjlab":
        register_all("mjlab")
        from allex_pen_spin.training.env_adapter import AllexEnvAdapter

        adapter = AllexEnvAdapter(
            task_id,
            backend="mjlab",
            device=args.device,
            jax_arrays=False,
            reuse_for_eval=False,
            share_actor_obs=args.share_actor_obs,
        )
        return adapter.prepare_envs(num_workers=1, seed=args.seed).env

    raise ValueError(f"Unsupported backend: {args.backend!r}")


def _build_policy(args: argparse.Namespace) -> tuple[Callable[[Any], np.ndarray], dict[str, Any]]:
    if args.mode in ("zero", "openloop"):
        zeros = np.zeros(hand.NUM_ACTIVE, dtype=np.float32)
        return (lambda _obs: zeros), {"mode": args.mode}

    if args.mode == "random":
        rng = np.random.default_rng(args.seed)
        return (
            lambda _obs: rng.uniform(-1.0, 1.0, size=(hand.NUM_ACTIVE,)).astype(np.float32)
        ), {"mode": "random", "seed": args.seed}

    if args.mode == "checkpoint":
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required when --mode checkpoint is selected")
        policy = load_flashsac_policy(
            args.checkpoint,
            use_eval_snapshot=not args.no_eval_snapshot,
            backend=args.policy_backend,
            jax_baseline_root=args.jax_baseline_root,
        )
        return policy, {"mode": "checkpoint", **policy.metadata}

    raise ValueError(f"Unknown mode: {args.mode!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("zero", "random", "openloop", "checkpoint"),
        default="zero",
        help="Policy source for the rollout",
    )
    parser.add_argument(
        "--backend",
        choices=("gymnasium", "mjlab"),
        default="gymnasium",
        help="Simulation backend",
    )
    parser.add_argument("--env", type=str, default=None, help="Registered task ID (defaults by backend)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="jax-baseline run dir or params/ dir")
    parser.add_argument(
        "--out",
        type=Path,
        default=paths.DOCS_DIR / "videos" / "eval_rollout",
        help="Output stem (writes <out>.mp4, <out>.gif, and <out>_metrics.json)",
    )
    parser.add_argument("--steps", type=int, default=300, help="Max control steps to roll out")
    parser.add_argument("--fps", type=int, default=25, help="Output video/GIF framerate")
    parser.add_argument("--seed", type=int, default=0, help="Environment & RNG seed")
    parser.add_argument("--clip", type=str, default=None, help="Optional clip name (e.g. clip_001)")
    parser.add_argument("--frame", type=int, default=None, help="Optional starting frame index")
    parser.add_argument("--camera", type=str, default="demo", help="Gymnasium camera name")
    parser.add_argument("--width", type=int, default=640, help="Gymnasium render width")
    parser.add_argument("--height", type=int, default=480, help="Gymnasium render height")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device for mjlab (default cpu)")
    parser.add_argument(
        "--policy-backend",
        choices=("numpy", "flax"),
        default="numpy",
        help="FlashSAC inference backend (default numpy for zero GPU VRAM overhead)",
    )
    parser.add_argument(
        "--no-eval-snapshot",
        action="store_true",
        help="Use live training policy_params instead of eval_snapshot",
    )
    parser.add_argument(
        "--share-actor-obs",
        action="store_true",
        help="Enable jax-baseline share_actor_obs when constructing MjlabSingleEnv",
    )
    parser.add_argument("--jax-baseline-root", type=Path, default=None, help="Optional path to jax-baseline repo")
    parser.add_argument("--title", type=str, default=None, help="Custom HUD title")
    parser.add_argument("--no-hud", action="store_true", help="Disable telemetry HUD overlay")
    parser.add_argument("--no-ghost", action="store_true", help="Hide the translucent ghost reference pen overlay")
    parser.add_argument(
        "--spin-axis",
        action="store_true",
        help="Draw the 3D right-hand-rule target spin axis arrow and plane ring when supported",
    )
    parser.add_argument("--gif-scale", type=float, default=0.75, help="GIF spatial downscale factor")
    parser.add_argument("--max-gif-frames", type=int, default=250, help="Max frames encoded into GIF")
    return parser.parse_args(argv)


def _spin_axis_owners(env: Any) -> list[Any]:
    """Find environment or command-term objects exposing ``show_spin_axis``."""
    owners: list[Any] = []
    unwrapped = getattr(env, "unwrapped", env)
    if hasattr(unwrapped, "show_spin_axis"):
        owners.append(unwrapped)
    vector = getattr(env, "_vector", None)
    for candidate in (getattr(vector, "env", None), getattr(env, "env", None), env, unwrapped):
        manager = getattr(candidate, "command_manager", None)
        if manager is None:
            continue
        for term_name in ("spin", "spin_command", "omega_cmd", "motion"):
            try:
                term = manager.get_term(term_name)
            except (KeyError, ValueError):
                continue
            if hasattr(term, "show_spin_axis") and term not in owners:
                owners.append(term)
    return owners


@contextmanager
def _spin_axis_overlay(env: Any, enabled: bool) -> Iterator[None]:
    """Enable 3D spin-axis scene overlay natively or via a non-intrusive MuJoCo render wrapper."""
    owners = _spin_axis_owners(env)
    if owners:
        saved = [owner.show_spin_axis for owner in owners]
        try:
            for owner in owners:
                owner.show_spin_axis = enabled
            yield
        finally:
            for owner, value in zip(owners, saved, strict=True):
                owner.show_spin_axis = value
        return

    unwrapped = getattr(env, "unwrapped", env)
    if not enabled or not (hasattr(unwrapped, "_renderer") and hasattr(unwrapped, "render")):
        yield
        return

    from allex_pen_spin.viz.ghost import add_spin_axis_to_scene

    orig_render = unwrapped.render

    def _render_with_spin_axis() -> Any:
        frame = orig_render()
        renderer = getattr(unwrapped, "_renderer", None)
        if frame is None or renderer is None:
            return frame
        origin_palm = None
        omega_palm = None
        if hasattr(unwrapped, "omega_cmd_palm"):
            omega_palm = np.asarray(unwrapped.omega_cmd_palm, dtype=np.float64).ravel()[:3]
            if hasattr(unwrapped, "get_state") and callable(unwrapped.get_state):
                state = unwrapped.get_state()
                origin_palm = np.asarray(state.pen_pos_palm, dtype=np.float64).ravel()[:3]
        elif getattr(unwrapped, "_episode", None) is not None and hasattr(unwrapped, "library"):
            ep = unwrapped._episode
            ref = unwrapped.library.reference(np.array([ep.clip_id]), np.array([ep.time_step]))
            origin_palm = np.asarray(ref.pen_pos_palm[0], dtype=np.float64)
            omega_palm = np.asarray(ref.pen_ang_vel_palm[0], dtype=np.float64)
        if origin_palm is not None and omega_palm is not None and np.linalg.norm(omega_palm) > 1e-4:
            add_spin_axis_to_scene(renderer.scene, origin_palm, omega_palm)
            return renderer.render()
        return frame

    unwrapped.render = _render_with_spin_axis
    try:
        yield
    finally:
        unwrapped.render = orig_render


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    task_id = args.env or DEFAULT_ENVS[args.backend]
    policy_fn, policy_meta = _build_policy(args)
    title = args.title or f"{task_id} [{args.mode}]"

    reset_options: dict[str, Any] | None = None
    if args.backend == "gymnasium" and (args.clip is not None or args.frame is not None):
        reset_options = {}
        if args.clip is not None:
            reset_options["clip"] = args.clip
        if args.frame is not None:
            reset_options["frame"] = args.frame

    env = _build_env(args)
    try:
        with _spin_axis_overlay(env, args.spin_axis):
            result = record_env_rollout(
                env,
                policy_fn,
                args.out,
                max_steps=args.steps,
                fps=args.fps,
                title=title,
                seed=args.seed,
                reset_options=reset_options,
                draw_hud=not args.no_hud,
                gif_scale=args.gif_scale,
                max_gif_frames=args.max_gif_frames,
                show_ghost_target=not args.no_ghost,
            )
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    m = result.metrics
    summary = {
        "backend": args.backend,
        "task_id": task_id,
        "policy": policy_meta,
        "mp4": str(result.mp4_path),
        "gif": str(result.gif_path),
        "num_frames": result.num_frames,
        "show_ghost_target": not args.no_ghost,
        "show_spin_axis": args.spin_axis,
        "metrics": m.to_dict(),
    }
    print(json.dumps(summary, indent=2))
    if m.reward_frac_of_max is not None or m.clip_return_frac_of_max is not None:
        ceiling_parts = [f"Return: {m.cum_reward:.2f}"]
        if m.max_possible_return is not None:
            ceiling_parts[-1] += f" / {m.max_possible_return:.2f} max"
        if m.reward_frac_of_max is not None:
            ceiling_parts.append(f"Step quality: {100.0 * m.reward_frac_of_max:.1f}% of theoretical max")
        if m.clip_return_frac_of_max is not None:
            ceiling_parts.append(f"Full-clip return: {100.0 * m.clip_return_frac_of_max:.1f}% of theoretical max")
        print(" | ".join(ceiling_parts))
    print(f"MP4: {result.mp4_path} ({result.mp4_path.stat().st_size / 1024:.1f} KB)")
    print(f"GIF: {result.gif_path} ({result.gif_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
