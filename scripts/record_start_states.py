#!/usr/bin/env python3
"""Record states in which a trained Mimic teacher holds the pen, as starts for episodes inside a clip.

    MUJOCO_GL=egl python scripts/record_start_states.py --teacher runs/mimic
    MUJOCO_GL=egl python scripts/record_start_states.py --teacher runs/synth_mimic \\
        --clip-names palm_synth --out data/allex_pen_spin_augmented/start_states_palm_synth.npz

The teacher follows every clip in mjlab with a little action noise. Half of the runs start on the first frame, the others
on the poses of the clip in the middle of it. Only runs that reach the end of their clip count, and a run from the middle
only counts once its grip has settled. A state is kept if the teacher can also go on from it after a reset.
``core.start_states`` describes the file, which all backends read.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

import torch
from torch import Tensor

from allex_pen_spin.backends.gym_env import MULTI_AXIS_OPTIONS
from allex_pen_spin.backends.gym_env.resources import CURATED_CLIPS, load_library
from allex_pen_spin.core.start_states import ARRAYS, StartStates
from allex_pen_spin.core.task_spec import DEFAULT_TASK

SETTLED_STEPS = 120  # Runs from a pose of the clip hold the pen reliably after this many steps.


class Rollouts:
    """Many copies of the teacher, each from a chosen clip frame and, optionally, a chosen state."""

    def __init__(self, teacher: Path, num_envs: int, noise: float, device: str, seed: int, clip_names="multi_axis"):
        from mjlab.envs import ManagerBasedRlEnv
        from train_blind_dagger import TorchActor

        from allex_pen_spin.backends.mjlab_env.env_cfg import make_env_cfg

        timing = replace(DEFAULT_TASK.timing, episode_length_s=60.0)  # Longer than every clip.
        options = MULTI_AXIS_OPTIONS | {"start_states": None, "clip_names": clip_names}
        cfg = make_env_cfg(**options, task_spec=replace(DEFAULT_TASK, timing=timing), obs_noise=False)
        cfg.scene.num_envs, cfg.seed, cfg.auto_reset = num_envs, seed, False
        self.env = ManagerBasedRlEnv(cfg, device=device)
        self.command = self.env.command_manager.get_term("motion")
        self.actor, self.noise = TorchActor.load(teacher, device), noise
        self.num_envs, self.device = num_envs, device

    @torch.no_grad()
    def run(self, clips: Tensor, steps: Tensor, states: Tensor | None, max_steps: int, record: bool = False):
        """``(survived, last step, states after each step)``. Survivors reach the end of the clip or ``max_steps``."""
        command = self.command
        command.sampler.sample = lambda count: (clips, steps)
        if states is not None:
            start = dict(zip(ARRAYS, states.split(list(ARRAYS.values()), dim=1), strict=True))
            command.starts.choose = lambda clip_ids, frames: (frames, start)
        self.env.reset()
        observation = self.env.observation_manager.compute(update_history=True)["actor"]
        alive = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        failed, last, recorded = ~alive, steps.clone(), []
        for _ in range(max_steps):
            action = self.actor(observation)
            action = (action + self.noise * torch.randn_like(action)).clamp(-1, 1)
            observations, _, terminated, truncated, _ = self.env.step(action)
            self.env._manual_reset_pending.zero_()  # Finished copies just run on. Nothing below reads them.
            observation = observations["actor"]
            if record:
                recorded.append(torch.cat(list(command.read_start().values()), dim=1).cpu())
            last[alive] = command.time_steps[alive]
            failed |= alive & terminated
            alive &= ~(terminated | truncated)
            if not alive.any():
                break
        return ~failed, last, recorded


def spread(lengths: np.ndarray, copies: int, first_share: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Clips in proportion to their length, with ``first_share`` of the runs on the first frame."""
    clips = rng.choice(len(lengths), size=copies, p=lengths / lengths.sum())
    inside = 1 + (rng.random(copies) * (lengths[clips] - 2)).astype(np.int64)
    return clips, np.where(rng.random(copies) < first_share, 0, inside)


def candidates(clips, starts, survived, last, lengths) -> tuple[np.ndarray, np.ndarray]:
    """``(run, step)`` of the states that may be kept: from good runs, with a settled grip and before the last frame."""
    begin = np.where(starts == 0, 1, starts + SETTLED_STEPS)
    count = np.where(survived, np.maximum(np.minimum(last, lengths[clips] - 2) - begin + 1, 0), 0)
    runs = np.repeat(np.arange(len(clips)), count)
    return runs, begin[runs] + np.arange(len(runs)) - np.repeat(np.cumsum(count) - count, count)


def limit(frames: np.ndarray, most: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of at most ``most`` random entries of each frame."""
    order = rng.permutation(len(frames))
    order = order[np.argsort(frames[order], kind="stable")]
    ordered = frames[order]
    first = np.maximum.accumulate(np.where(np.r_[True, ordered[1:] != ordered[:-1]], np.arange(len(order)), 0))
    return order[np.arange(len(order)) - first < most]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--clip-names", nargs="+", help="Clips, or one curated set such as palm_synth. Needs --out. (default: the multi-axis set)")
    parser.add_argument("--out", type=Path, help=f"(default: {MULTI_AXIS_OPTIONS['start_states']})")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=2, help="Batches of whole-clip runs")
    parser.add_argument("--per-frame", type=int, default=8, help="Most states kept per clip frame")
    parser.add_argument("--noise", type=float, default=0.05, help="Standard deviation of the action noise")
    parser.add_argument("--check-steps", type=int, default=150, help="Steps that the teacher must go on from a state")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.clip_names and args.out is None:
        parser.error("--clip-names needs --out, so that the states of the multi-axis set are not replaced")
    args.out = args.out or MULTI_AXIS_OPTIONS["start_states"]
    names = args.clip_names or MULTI_AXIS_OPTIONS["clip_names"]
    if isinstance(names, list):
        names = names[0] if len(names) == 1 and names[0] in CURATED_CLIPS else tuple(names)

    library = load_library(names, "quartic", clip_dir=MULTI_AXIS_OPTIONS["clip_dir"])
    lengths, rng, began = np.asarray(library.lengths), np.random.default_rng(args.seed), time.perf_counter()
    torch.manual_seed(args.seed)
    rollouts = Rollouts(args.teacher, args.num_envs, args.noise, args.device, args.seed, names)

    def tensor(array: np.ndarray, dtype: torch.dtype = torch.long) -> Tensor:
        return torch.as_tensor(array, dtype=dtype, device=args.device)

    def report(text: str) -> None:
        print(f"[{time.perf_counter() - began:5.0f} s] {text}", flush=True)

    found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for number in range(args.rounds):
        clips, starts = spread(lengths, args.num_envs, 0.5, rng)
        survived, last, recorded = rollouts.run(tensor(clips), tensor(starts), None, int(lengths.max()), record=True)
        survived, last = survived.cpu().numpy(), last.cpu().numpy()
        runs, steps = candidates(clips, starts, survived, last, lengths)
        kept = limit(library.frame_ids(clips[runs], steps), 2 * args.per_frame, rng)
        runs, steps = runs[kept], steps[kept]
        table = torch.stack(recorded).numpy()
        found.append((clips[runs], steps, table[steps - starts[runs] - 1, runs]))
        first = starts == 0
        report(f"round {number + 1}: {survived[first].mean():.1%} from the first frame, {survived[~first].mean():.1%} from clip poses")
    clips, steps, table = (np.concatenate(parts) for parts in zip(*found, strict=True))
    kept = limit(library.frame_ids(clips, steps), 2 * args.per_frame, rng)
    clips, steps, table = clips[kept], steps[kept], table[kept]

    held = np.zeros(len(clips), dtype=bool)
    for begin in range(0, len(clips), args.num_envs):
        rows = np.arange(begin, begin + args.num_envs) % len(clips)  # The last batch is filled up from the first.
        survived, _, _ = rollouts.run(tensor(clips[rows]), tensor(steps[rows]), tensor(table[rows], torch.float32), args.check_steps)
        fresh = rows >= begin
        held[rows[fresh]] = survived.cpu().numpy()[fresh]
    report(f"{held.mean():.1%} of {len(held)} states let the teacher go on for {args.check_steps} steps")

    rows = np.flatnonzero(held)
    rows = rows[limit(library.frame_ids(clips[rows], steps[rows]), args.per_frame, rng)]
    order = np.lexsort((steps[rows], clips[rows]))
    clips, steps, table = clips[rows][order], steps[rows][order], table[rows][order]
    arrays = dict(zip(ARRAYS, np.split(table, np.cumsum(list(ARRAYS.values()))[:-1], axis=1), strict=True))
    teacher = args.teacher.resolve()
    StartStates.save(
        args.out, library, clips, steps, arrays,
        teacher=str(teacher.relative_to(REPO) if teacher.is_relative_to(REPO) else teacher),
        noise=args.noise, check_steps=args.check_steps, seed=args.seed,
    )  # fmt: skip

    states = StartStates.load(args.out, library)
    print(f"\n{'clip':28s} frames with a state   states per frame   longest gap")
    for clip, name in enumerate(library.names):
        inside = slice(library.starts[clip] + 1, library.ends[clip] - 1)
        count, gap = states.count[inside], np.arange(1, lengths[clip] - 1) - states.nearest[inside]
        print(f"{name:28s} {(count > 0).mean():18.1%} {count.mean():18.1f} {gap.max():13d}")
    report(f"wrote {len(clips)} states to {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
